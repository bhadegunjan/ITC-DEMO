"""Exception hierarchy.

Two families exist on purpose:

* INPUT / CONFIGURATION errors are programming or deployment mistakes. They are RAISED to the
  caller (before any network I/O) so they cannot be mistaken for delivery problems.
* ATTEMPT errors describe how ONE HTTP attempt failed. ``client.py`` raises them and
  ``delivery_service.py`` consumes them; callers of the public API never see them, because
  they are turned into a ``DeliveryResult`` with ``status=FAILED``.

Messages must never contain secrets, tokens, recipe content or response bodies.
"""

from __future__ import annotations

from .models import FailureReason


class WebhookDeliveryError(Exception):
    """Base class for every error raised by this package (catch this to catch them all)."""


class ConfigurationError(WebhookDeliveryError):
    """Configuration is missing, malformed or unsafe (raised at startup / first use)."""


class InvalidWebhookURLError(WebhookDeliveryError):
    """A URL failed validation (scheme, host, credentials, private address, ...)."""


class InvalidPayloadError(WebhookDeliveryError):
    """request_id / delivery_id / recipe_response failed validation (caller bug)."""


class DeliveryConflictError(WebhookDeliveryError):
    """The same delivery_id was reused with a different payload or destination (caller bug)."""


class DeliveryAttemptError(WebhookDeliveryError):
    """Base class for the outcome of one failed HTTP attempt."""

    def __init__(
        self,
        reason: FailureReason,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Store the failure category, HTTP status and server-requested retry delay."""
        super().__init__(message)
        self.reason = reason  # machine-readable category
        self.status_code = status_code  # HTTP status if a response arrived, else None
        self.retry_after = retry_after  # seconds the server asked us to wait, if it said so


class RetryableDeliveryError(DeliveryAttemptError):
    """The attempt failed in a way that may succeed if repeated (timeouts, 5xx, 429, ...)."""


class PermanentDeliveryError(DeliveryAttemptError):
    """The attempt failed in a way that repeating cannot fix (400, 401, 403, 404, ...)."""
