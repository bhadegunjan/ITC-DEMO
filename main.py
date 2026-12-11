
"""Expose webhook delivery and Firestore status updates through Cloud Run."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from google.api_core.exceptions import GoogleAPIError, NotFound
from google.cloud import firestore
from pydantic import BaseModel, ConfigDict, Field

from webhook_delivery import (
    WebhookConfig,
    WebhookDeliveryService,
    configure_logging,
    deliver_recipe_webhook,
)
from webhook_delivery.exceptions import ConfigurationError, InvalidPayloadError


logger = logging.getLogger(__name__)


class DeliveryRequest(BaseModel):
    """Validate incoming recipe delivery requests."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    delivery_id: str = Field(min_length=1)
    recipe_document_id: str = Field(min_length=1)
    recipe_response: dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize webhook and Firestore clients and close resources."""

    configure_logging()

    config = WebhookConfig.load()

    app.state.delivery_service = WebhookDeliveryService(config)
    app.state.frontend_configured = bool(config.frontend_webhook_url)

    project_id = (
        os.getenv("GCP_PROJECT_ID")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
    )
    database_id = os.getenv("FIRESTORE_DATABASE", "webhookdb")

    app.state.firestore_client = firestore.Client(
        project=project_id,
        database=database_id,
    )

    try:
        yield
    finally:
        await app.state.delivery_service.aclose()
        await asyncio.to_thread(app.state.firestore_client.close)


app = FastAPI(
    title="Recipe Webhook Delivery API",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """Report whether the Cloud Run application is running."""

    return {"status": "healthy"}


@app.get("/ready")
async def readiness(request: Request):
    """Report whether the frontend destination is configured."""

    if not request.app.state.frontend_configured:
        return {
            "status": "not_ready",
            "reason": "frontend_webhook_url_not_configured",
        }

    return {"status": "ready"}


async def update_firestore_webhook_status(
    request: Request,
    recipe_document_id: str,
    status: str,
):
    """Update webhook delivery status in the generated_recipes collection."""

    doc_ref = (
        request.app.state.firestore_client
        .collection("generated_recipes")
        .document(recipe_document_id)
    )

    await asyncio.to_thread(
        doc_ref.update,
        {"webhook_status": status},
    )


@app.post("/deliver")
async def deliver(payload: DeliveryRequest, request: Request):
    """Deliver recipes and update their Firestore webhook status."""

    if not request.app.state.frontend_configured:
        raise HTTPException(
            status_code=503,
            detail="Frontend webhook URL has not been configured.",
        )

    try:
        result = await deliver_recipe_webhook(
            recipe_response=payload.recipe_response,
            request_id=payload.request_id,
            delivery_id=payload.delivery_id,
            service=request.app.state.delivery_service,
        )

    except InvalidPayloadError:
        raise HTTPException(
            status_code=422,
            detail="Invalid webhook payload.",
        ) from None

    except ConfigurationError:
        raise HTTPException(
            status_code=503,
            detail="Webhook configuration is incomplete.",
        ) from None

    webhook_status = "delivered" if result.succeeded else "failed"

    firestore_status_updated = False
    firestore_error = None

    try:
        await update_firestore_webhook_status(
            request=request,
            recipe_document_id=payload.recipe_document_id,
            status=webhook_status,
        )

        firestore_status_updated = True

        logger.info(
            "Firestore webhook status updated",
            extra={
                "request_id": payload.request_id,
                "delivery_id": payload.delivery_id,
                "recipe_document_id": payload.recipe_document_id,
                "webhook_status": webhook_status,
            },
        )

    except NotFound:
        logger.exception(
            "Firestore recipe document not found",
            extra={
                "recipe_document_id": payload.recipe_document_id,
                "delivery_id": payload.delivery_id,
            },
        )
        firestore_error = "recipe_document_not_found"

    except GoogleAPIError:
        logger.exception(
            "Firestore webhook status update failed",
            extra={
                "recipe_document_id": payload.recipe_document_id,
                "delivery_id": payload.delivery_id,
            },
        )
        firestore_error = "firestore_update_failed"

    except Exception:
        logger.exception(
            "Unexpected Firestore update error",
            extra={
                "recipe_document_id": payload.recipe_document_id,
                "delivery_id": payload.delivery_id,
            },
        )
        firestore_error = "unexpected_firestore_error"

    return {
        **result.model_dump(mode="json"),
        "succeeded": result.succeeded,
        "webhook_status": webhook_status,
        "firestore_status_updated": firestore_status_updated,
        "firestore_error": firestore_error,
    }
