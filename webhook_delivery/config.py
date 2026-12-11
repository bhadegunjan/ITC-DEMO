"""Environment-driven configuration for the webhook delivery module.

No secrets are hard-coded. ``WebhookConfig.load()`` reads a ``.env`` file (via the tiny
``env_loader``) merged under the real environment; ``WebhookConfig.from_env(mapping)`` reads
an explicit mapping (handy for tests). URL rules live in ``url_validation.py``.

All durations are in seconds.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from .env_loader import load_environment
from .exceptions import ConfigurationError, InvalidWebhookURLError
from .url_validation import validate_webhook_url

# Headers this module sets itself. Operators may not override them through
# WEBHOOK_EXTRA_HEADERS, otherwise a typo could silently disable auth or idempotency.
RESERVED_HEADERS = frozenset(
    {
        "authorization",
        "content-type",
        "content-length",
        "host",
        "idempotency-key",
        "x-webhook-delivery-id",
        "x-webhook-request-id",
        "x-webhook-event-type",
        "x-webhook-attempt",
        "x-webhook-timestamp",
        "x-webhook-signature",
    }
)
# RFC 9110 "token" characters: the only characters allowed in an HTTP header name.
_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")

# Environment variable name -> WebhookConfig field name.
# When two variables map to one field, the LATER one wins (so FRONTEND_WEBHOOK_URL beats the
# legacy alias WEBHOOK_FRONTEND_URL).
_ENV_FIELDS: dict[str, str] = {
    "APP_ENV": "environment",
    "WEBHOOK_FRONTEND_URL": "frontend_webhook_url",  # legacy alias, kept for compatibility
    "FRONTEND_WEBHOOK_URL": "frontend_webhook_url",
    "ACK_TIMEOUT_SECONDS": "ack_timeout_seconds",
    "MAX_ATTEMPTS": "max_attempts",
    "INITIAL_RETRY_DELAY_SECONDS": "initial_retry_delay_seconds",
    "MAX_RETRY_DELAY_SECONDS": "max_retry_delay_seconds",
    "BACKOFF_MULTIPLIER": "backoff_multiplier",
    "RETRY_AFTER_MAX_SECONDS": "retry_after_max_seconds",
    "HTTP_CONNECT_TIMEOUT": "http_connect_timeout",
    "HTTP_READ_TIMEOUT": "http_read_timeout",
    "ACK_REQUIRE_BODY": "ack_require_body",
    "ACK_SUCCESS_STATUS": "ack_success_status",
    "INVALID_ACK_RETRYABLE": "invalid_ack_retryable",
    "MAX_ACK_BODY_BYTES": "max_ack_body_bytes",
    "RETRY_PERMANENT_FAILURES": "retry_permanent_failures",
    "IDEMPOTENCY_CACHE_MAX_ENTRIES": "idempotency_cache_max_entries",
    "IDEMPOTENCY_CACHE_TTL_SECONDS": "idempotency_cache_ttl_seconds",
    "WEBHOOK_AUTH_TOKEN": "webhook_auth_token",
    "WEBHOOK_SIGNING_SECRET": "webhook_signing_secret",
    "ALLOW_UNAUTHENTICATED_WEBHOOKS": "allow_unauthenticated",
    "LOG_LEVEL": "log_level",
}


class WebhookConfig(BaseModel):
    """Validated, immutable configuration. Invalid values fail at load time, not mid-delivery."""

    # frozen=True: config cannot change while deliveries are running.
    # extra="forbid": a misspelt field name is an error, not silently ignored.
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Safe default: "production" enforces HTTPS + authentication, so forgetting to set
    # APP_ENV fails closed instead of running insecurely.
    environment: Literal["development", "test", "staging", "production"] = "production"

    # --- destination --------------------------------------------------------------------
    # Default frontend webhook URL. Callers may still pass an explicit URL per delivery.
    frontend_webhook_url: str | None = None

    # --- acknowledgement / retry ------------------------------------------------------
    ack_timeout_seconds: float = Field(default=10.0, gt=0, le=300)
    # TOTAL attempts INCLUDING the first one. The upper bound (20) makes "retry forever" impossible.
    max_attempts: int = Field(default=5, ge=1, le=20)
    initial_retry_delay_seconds: float = Field(default=1.0, ge=0, le=3600)
    max_retry_delay_seconds: float = Field(default=60.0, gt=0, le=3600)
    backoff_multiplier: float = Field(default=2.0, ge=1.0, le=10.0)
    retry_after_max_seconds: float = Field(default=300.0, ge=0, le=3600)
    # Extra HTTP status codes (4xx/5xx) to treat as temporary, in addition to 408/429/5xx.
    extra_retryable_status_codes: tuple[int, ...] = ()
    # Escape hatch: also retry failures normally classified as permanent (400/401/403/404...).
    # Default False because repeating a rejected request cannot succeed and wastes resources.
    retry_permanent_failures: bool = False

    # --- HTTP timeouts ---------------------------------------------------------------
    http_connect_timeout: float = Field(default=3.0, gt=0, le=300)
    http_read_timeout: float = Field(default=10.0, gt=0, le=300)

    # --- acknowledgement contract (ASSUMPTION: confirm with the frontend team) ----------
    ack_require_body: bool = True  # False => any HTTP 2xx counts as an acknowledgement
    ack_success_status: str = Field(default="acknowledged", min_length=1, max_length=64)
    invalid_ack_retryable: bool = True  # False => an invalid ACK is a permanent failure
    max_ack_body_bytes: int = Field(default=16_384, ge=1, le=1_048_576)

    # --- in-process idempotency cache (successful deliveries only) ------------------
    idempotency_cache_max_entries: int = Field(default=1000, ge=0, le=1_000_000)  # 0 disables
    idempotency_cache_ttl_seconds: float = Field(default=3600.0, gt=0)

    # --- authentication ----------------------------------------------------------------
    # SecretStr hides the value in repr()/logs/model_dump(); call .get_secret_value() to use it.
    webhook_auth_token: SecretStr | None = None  # sent as "Authorization: Bearer <token>"
    webhook_signing_secret: SecretStr | None = None  # enables HMAC-SHA256 request signing
    allow_unauthenticated: bool = False
    extra_headers: dict[str, str] = Field(default_factory=dict)

    log_level: str = "INFO"

    @field_validator("extra_headers")
    @classmethod
    def _check_extra_headers(cls, value: dict[str, str]) -> dict[str, str]:
        """Reject invalid header names and names reserved by this package."""
        for name in value:
            if not _HEADER_NAME.fullmatch(name):
                raise ValueError("invalid header name in extra_headers")
            if name.lower() in RESERVED_HEADERS:
                raise ValueError("extra_headers may not override a reserved header")
        return value

    @field_validator("extra_retryable_status_codes")
    @classmethod
    def _check_status_codes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        """Allow only 4xx/5xx codes as extra retryable statuses."""
        for code in value:
            # Only error statuses make sense here: a 2xx must never be "retried".
            if not 400 <= code <= 599:
                raise ValueError("extra retryable status codes must be between 400 and 599")
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> WebhookConfig:
        """Cross-field rules that single-field validators cannot express."""
        # The cap must not be smaller than the base delay, otherwise backoff makes no sense.
        if self.max_retry_delay_seconds < self.initial_retry_delay_seconds:
            raise ValueError("max_retry_delay_seconds must be >= initial_retry_delay_seconds")
        # Outside development/test, an unauthenticated webhook is almost always a mistake.
        if (
            self.strict_security
            and not self.allow_unauthenticated
            and self.webhook_auth_token is None
            and self.webhook_signing_secret is None
        ):
            raise ValueError(
                "staging/production requires WEBHOOK_AUTH_TOKEN and/or WEBHOOK_SIGNING_SECRET "
                "(or ALLOW_UNAUTHENTICATED_WEBHOOKS=true, not recommended)"
            )
        # Validate the configured URL NOW so a bad .env fails at startup, not on first delivery.
        if self.frontend_webhook_url is not None:
            try:
                validate_webhook_url(self.frontend_webhook_url, strict=self.strict_security)
            except InvalidWebhookURLError as exc:
                raise ValueError(f"FRONTEND_WEBHOOK_URL: {exc}") from None
        return self

    @property
    def strict_security(self) -> bool:
        """True when HTTPS, non-private hosts and authentication are enforced."""
        return self.environment in ("staging", "production")

    @property
    def webhook_frontend_url(self) -> str | None:
        """Backward-compatible alias of ``frontend_webhook_url`` (the older field name)."""
        return self.frontend_webhook_url

    @classmethod
    def load(
        cls,
        env_file: str | os.PathLike[str] | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> WebhookConfig:
        """Recommended entry point: ``.env`` file (see env_loader) + the real environment."""
        return cls.from_env(load_environment(env_file, environ=environ))

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> WebhookConfig:
        """Build configuration from a mapping (defaults to ``os.environ``).

        Blank values are treated as "not set", so ``WEBHOOK_AUTH_TOKEN=`` in .env is fine.
        Raises ``ConfigurationError`` with a message that never includes secret values.
        """
        env = os.environ if environ is None else environ
        raw: dict[str, Any] = {}
        # Copy every known variable that is set and non-blank.
        for env_name, field_name in _ENV_FIELDS.items():
            value = env.get(env_name)
            if value is not None and value.strip():
                raw[field_name] = value.strip()

        # EXTRA_RETRYABLE_STATUS_CODES is a comma separated list, e.g. "409,425".
        codes_raw = env.get("EXTRA_RETRYABLE_STATUS_CODES")
        if codes_raw and codes_raw.strip():
            try:
                raw["extra_retryable_status_codes"] = tuple(
                    int(part) for part in codes_raw.split(",") if part.strip()
                )
            except ValueError:
                raise ConfigurationError(
                    "EXTRA_RETRYABLE_STATUS_CODES must be comma separated integers"
                ) from None

        # WEBHOOK_EXTRA_HEADERS is a JSON object of static headers, e.g. {"X-Client-Id": "x"}.
        headers_raw = env.get("WEBHOOK_EXTRA_HEADERS")
        if headers_raw and headers_raw.strip():
            try:
                headers = json.loads(headers_raw)
            except json.JSONDecodeError:
                raise ConfigurationError("WEBHOOK_EXTRA_HEADERS must be valid JSON") from None
            if not isinstance(headers, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
            ):
                raise ConfigurationError(
                    "WEBHOOK_EXTRA_HEADERS must be a JSON object with string values"
                )
            raw["extra_headers"] = headers

        try:
            # pydantic converts the strings ("5" -> 5, "true" -> True) and validates ranges.
            return cls.model_validate(raw)
        except ValidationError as exc:
            # Report only field locations and messages, NEVER the offending input values:
            # a bad value in WEBHOOK_AUTH_TOKEN-adjacent settings must not leak into logs.
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'config'}: {err['msg']}"
                for err in exc.errors(include_input=False, include_url=False)
            )
            raise ConfigurationError(f"Invalid webhook configuration: {problems}") from None
