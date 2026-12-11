"""Payload preparation: validate caller input, build the WebhookPayload, serialise it ONCE.

No network code and no retry logic. Every failure here is a caller bug and is raised as
``InvalidPayloadError`` BEFORE anything is sent.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import ValidationError

from .exceptions import InvalidPayloadError
from .idempotency import fingerprint
from .models import WebhookPayload


@dataclass(frozen=True)
class PreparedPayload:
    """A validated payload with its serialised bytes and idempotency fingerprint."""

    payload: WebhookPayload
    body: bytes  # serialised once; re-sent byte-for-byte on every retry
    content_fingerprint: str  # identifies "the same delivery" for duplicate protection


def build_payload(
    *,
    recipe_response: dict[str, Any],
    request_id: str,
    delivery_id: str,
    event_type: str,
    timestamp: datetime,
) -> WebhookPayload:
    """Validate the inputs and build the payload; raise ``InvalidPayloadError`` if invalid."""
    try:
        return WebhookPayload(
            request_id=request_id,
            delivery_id=delivery_id,
            event_type=event_type,
            timestamp=timestamp,
            recipe_response=recipe_response,
        )
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise InvalidPayloadError(f"invalid webhook payload: {problems}") from None


def prepare_payload(
    *,
    recipe_response: dict[str, Any],
    request_id: str,
    delivery_id: str,
    event_type: str,
    timestamp: datetime,
    target: str,
) -> PreparedPayload:
    """Build the payload, serialise it once and fingerprint it for the given destination."""
    payload = build_payload(
        recipe_response=recipe_response,
        request_id=request_id,
        delivery_id=delivery_id,
        event_type=event_type,
        timestamp=timestamp,
    )
    try:
        body = payload.to_json_bytes()
        content_fingerprint = fingerprint(payload, target)
    except (TypeError, ValueError):
        raise InvalidPayloadError(
            "recipe_response must be JSON-serialisable (no NaN/Inf or custom objects)"
        ) from None
    return PreparedPayload(payload, body, content_fingerprint)
