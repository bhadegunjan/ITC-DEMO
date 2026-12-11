"""Outbound webhook delivery and failure handling for the Recipe Generation System.

Public API (stable):
    deliver_recipe_webhook(...)   - one-call entry point for the external backend
    WebhookDeliveryService        - the service behind it (own it for custom wiring)
    WebhookConfig                 - validated, env-driven configuration
    DeliveryResult / DeliveryStatus / FailureReason - structured outcome types

Importing this package has no side effects: no environment is read and no I/O is done.
"""

from .config import WebhookConfig
from .delivery_service import (
    GENERATE_MORE_EVENT_TYPE,
    WebhookDeliveryService,
    deliver_generate_more_webhook,
    deliver_recipe_webhook,
    generate_delivery_id,
    get_default_service,
    shutdown_default_service,
)
from .exceptions import (
    ConfigurationError,
    DeliveryConflictError,
    InvalidPayloadError,
    InvalidWebhookURLError,
    WebhookDeliveryError,
)
from .logging_config import configure_logging
from .models import (
    AttemptOutcome,
    AttemptRecord,
    DeliveryResult,
    DeliveryStatus,
    FailureReason,
    WebhookPayload,
)
from .retry_policy import RetryPolicy, parse_retry_after
from .signing import compute_signature, verify_signature
from .url_validation import validate_webhook_url

__version__ = "1.1.0"

__all__ = [
    "GENERATE_MORE_EVENT_TYPE",
    "AttemptOutcome",
    "AttemptRecord",
    "ConfigurationError",
    "DeliveryConflictError",
    "DeliveryResult",
    "DeliveryStatus",
    "FailureReason",
    "InvalidPayloadError",
    "InvalidWebhookURLError",
    "RetryPolicy",
    "WebhookConfig",
    "WebhookDeliveryError",
    "WebhookDeliveryService",
    "WebhookPayload",
    "compute_signature",
    "configure_logging",
    "deliver_generate_more_webhook",
    "deliver_recipe_webhook",
    "generate_delivery_id",
    "get_default_service",
    "parse_retry_after",
    "shutdown_default_service",
    "validate_webhook_url",
    "verify_signature",
]