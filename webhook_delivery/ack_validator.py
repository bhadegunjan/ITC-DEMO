
"""Validate frontend webhook acknowledgement responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .config import WebhookConfig
from .exceptions import PermanentDeliveryError, RetryableDeliveryError
from .models import FailureReason


@dataclass(frozen=True)
class AckResult:
    """Represent a successfully validated acknowledgement."""

    status_code: int
    duplicate: bool = False


def invalid_ack(
    config: WebhookConfig,
    detail: str,
    status: int | None = None,
) -> RetryableDeliveryError | PermanentDeliveryError:
    """Build an invalid acknowledgement error using configured retry behaviour."""

    message = f"invalid acknowledgement: {detail}"

    error_type = (
        RetryableDeliveryError
        if config.invalid_ack_retryable
        else PermanentDeliveryError
    )

    return error_type(
        FailureReason.INVALID_ACKNOWLEDGEMENT,
        message,
        status_code=status,
    )


def validate_acknowledgement(
    config: WebhookConfig,
    status: int,
    body: bytes,
    delivery_id: str,
) -> AckResult:
    """Validate HTTP response status, JSON structure, and delivery identity."""

    # Only HTTP 200 is accepted by the assumed frontend contract.
    if status != 200:
        raise invalid_ack(
            config,
            f"expected HTTP 200, got {status}",
            status,
        )

    # Decode and parse the response as JSON.
    try:
        document: Any = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        raise invalid_ack(
            config,
            "response body is not valid JSON",
            status,
        ) from None

    # The response must be a JSON object.
    if not isinstance(document, dict):
        raise invalid_ack(
            config,
            "response body is not a JSON object",
            status,
        )

    # Verify the acknowledgement status.
    if document.get("status") != config.ack_success_status:
        raise invalid_ack(
            config,
            "unexpected acknowledgement status",
            status,
        )

    # Verify that the acknowledgement belongs to this delivery.
    if document.get("delivery_id") != delivery_id:
        raise invalid_ack(
            config,
            "delivery_id mismatch",
            status,
        )

    # Only an explicit boolean true means the receiver reported a duplicate.
    duplicate = document.get("duplicate") is True

    return AckResult(
        status_code=status,
        duplicate=duplicate,
    )
