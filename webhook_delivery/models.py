"""Data models: the webhook payload, a record of each attempt, and the final result.

Everything here is plain data + validation. There is no network code in this file, so it
can be imported and tested in isolation.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

# IDs are placed in HTTP headers and log lines. Restricting the alphabet prevents header
# injection (e.g. a newline inside an ID) and keeps log output clean.
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}$")
# event_type looks like "recipe.generated": dotted, lowercase words.
EVENT_TYPE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")


class DeliveryStatus(StrEnum):
    """Final state of a whole delivery. There is no 'pending' because deliver() returns last."""

    SUCCESS = "SUCCESS"  # a VALID acknowledgement was received
    FAILED = "FAILED"  # permanent error, or attempts exhausted


class AttemptOutcome(StrEnum):
    """What happened in ONE HTTP attempt."""

    ACKNOWLEDGED = "ACKNOWLEDGED"
    RETRYABLE_FAILURE = "RETRYABLE_FAILURE"  # we will (or would) try again
    PERMANENT_FAILURE = "PERMANENT_FAILURE"  # trying again cannot help


class FailureReason(StrEnum):
    """Machine-readable error category, used in results and in logs (``error_category``)."""

    # --- retryable categories -------------------------------------------------
    TIMEOUT = "TIMEOUT"  # httpx connect/read/write/pool timeout
    ACK_TIMEOUT = "ACK_TIMEOUT"  # overall per-attempt acknowledgement deadline passed
    NETWORK_ERROR = "NETWORK_ERROR"  # connection refused/reset, DNS failure, ...
    RATE_LIMITED = "RATE_LIMITED"  # HTTP 429
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"  # HTTP 408
    SERVER_ERROR = "SERVER_ERROR"  # HTTP 5xx
    RETRYABLE_STATUS = "RETRYABLE_STATUS"  # a code listed in EXTRA_RETRYABLE_STATUS_CODES
    INVALID_ACKNOWLEDGEMENT = "INVALID_ACKNOWLEDGEMENT"  # retryable unless configured otherwise
    # --- permanent categories -------------------------------------------------
    BAD_REQUEST = "BAD_REQUEST"  # HTTP 400
    AUTH_REJECTED = "AUTH_REJECTED"  # HTTP 401 / 403
    NOT_FOUND = "NOT_FOUND"  # HTTP 404 / 410: the URL is wrong or gone
    CLIENT_ERROR = "CLIENT_ERROR"  # any other 4xx
    REDIRECT_NOT_ALLOWED = "REDIRECT_NOT_ALLOWED"  # HTTP 3xx (never followed)
    UNEXPECTED_STATUS = "UNEXPECTED_STATUS"  # 1xx or other non-standard status
    INVALID_WEBHOOK_URL = "INVALID_WEBHOOK_URL"  # URL failed validation, nothing was sent
    UNEXPECTED_ERROR = "UNEXPECTED_ERROR"  # a bug / unknown exception (never retried)


class WebhookPayload(BaseModel):
    """The JSON document POSTed to the frontend.

    ``recipe_response`` is carried through untouched. The bytes are produced ONCE per
    delivery by :meth:`to_json_bytes` and re-sent byte-for-byte on every retry.
    """

    # frozen: nobody can mutate the payload between attempts. extra="forbid": typos fail loudly.
    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: str  # ties the webhook back to the original user request
    delivery_id: str  # identifies THIS delivery; identical on every retry (idempotency key)
    event_type: str = "recipe.generated"
    # Set once when the payload is created, so every retry carries the same timestamp.
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    recipe_response: dict[str, Any]  # the already-generated recipe JSON from the other backend

    @field_validator("request_id", "delivery_id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        """Require request_id / delivery_id to match the safe ID alphabet."""
        # Reject anything outside the safe alphabet (see ID_PATTERN above).
        if not ID_PATTERN.fullmatch(value):
            raise ValueError("must match [A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
        return value

    @field_validator("event_type")
    @classmethod
    def _check_event_type(cls, value: str) -> str:
        """Require a dotted lowercase event type such as ``recipe.generated``."""
        if not EVENT_TYPE_PATTERN.fullmatch(value):
            raise ValueError("must be a dotted lowercase name such as 'recipe.generated'")
        return value

    @field_validator("timestamp")
    @classmethod
    def _check_timestamp(cls, value: datetime) -> datetime:
        """Require a timezone-aware timestamp and normalise it to UTC."""
        # A naive datetime is ambiguous (which timezone?), so require tz-aware and store UTC.
        if value.tzinfo is None:
            raise ValueError("must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("recipe_response")
    @classmethod
    def _check_recipe(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Reject an empty recipe_response."""
        # An empty recipe almost certainly means an upstream bug; refuse to deliver it.
        if not value:
            raise ValueError("must not be empty")
        return value

    @property
    def timestamp_iso(self) -> str:
        """ISO-8601 UTC timestamp ending in 'Z' (e.g. 2026-12-07T10:15:30.123456Z)."""
        return self.timestamp.isoformat().replace("+00:00", "Z")

    def to_json_bytes(self) -> bytes:
        """Serialise to compact UTF-8 JSON WITHOUT touching recipe fields.

        Raises ``TypeError`` / ``ValueError`` when ``recipe_response`` holds values that are
        not JSON-native (sets, custom objects) or contains NaN/Infinity. We refuse to
        silently stringify them because that would change the recipe.
        """
        document = {
            "request_id": self.request_id,
            "delivery_id": self.delivery_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp_iso,
            "recipe_response": self.recipe_response,
        }
        return json.dumps(
            document,
            ensure_ascii=False,  # keep non-ASCII (e.g. Hindi) readable, not \u-escaped
            separators=(",", ":"),  # compact: no spaces
            allow_nan=False,  # NaN/Infinity are not valid JSON
        ).encode("utf-8")


class AttemptRecord(BaseModel):
    """What happened in one HTTP attempt. Never contains bodies or secrets."""

    model_config = ConfigDict(frozen=True)

    attempt_number: int  # 1-based; attempt 1 is the initial delivery
    outcome: AttemptOutcome
    reason: FailureReason | None = None  # None when the attempt was acknowledged
    status_code: int | None = None  # None when no HTTP response arrived (timeout, network)
    duration_seconds: float
    retry_delay_seconds: float | None = None  # the pause scheduled AFTER this attempt


class DeliveryResult(BaseModel):
    """Final, structured outcome of one delivery (returned by the public API)."""

    model_config = ConfigDict(frozen=True)

    status: DeliveryStatus
    request_id: str
    delivery_id: str
    attempts_made: int  # number of HTTP attempts actually performed
    max_attempts: int  # the configured limit (includes the initial attempt)
    attempts: list[AttemptRecord]  # one entry per attempt, in order
    failure_reason: FailureReason | None = None  # error category of the LAST failure
    retries_exhausted: bool = False  # True only if we ran out of attempts on retryable errors
    final_status_code: int | None = None
    acknowledged_duplicate: bool = False  # receiver said it had already processed this id
    duplicate_suppressed: bool = False  # THIS process answered without sending again
    started_at: datetime
    finished_at: datetime
    total_duration_seconds: float

    @property
    def succeeded(self) -> bool:
        """Convenience: True only for SUCCESS (i.e. a valid acknowledgement was received)."""
        return self.status is DeliveryStatus.SUCCESS
