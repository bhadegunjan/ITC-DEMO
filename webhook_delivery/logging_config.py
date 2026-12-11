"""Structured (JSON) logging with built-in redaction.

Safety rules enforced HERE so individual call sites cannot get them wrong:

* Fields whose NAME looks sensitive (token, secret, authorization, signature, recipe, body,
  payload, headers, ...) are replaced by ``[REDACTED]``.
* Any registered secret VALUE (see :func:`register_secret`) is scrubbed from every string.
* Tracebacks are never emitted (they can embed URLs or headers); only the exception CLASS
  NAME is logged.

Standard fields used by the delivery code: ``delivery_id``, ``request_id``,
``attempt_number``, ``http_status``, ``error_category``, ``elapsed_ms``.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from enum import Enum
from typing import Any, TextIO

LOGGER_NAME = "webhook_delivery"
REDACTED = "[REDACTED]"
# If a log field name CONTAINS any of these words its value is replaced by [REDACTED].
SENSITIVE_KEY_PARTS = (
    "secret",
    "token",
    "authorization",
    "password",
    "signature",
    "api_key",
    "apikey",
    "cookie",
    "header",
    "recipe",
    "body",
    "payload",
    "content",
)
_MAX_VALUE_LENGTH = 300  # long strings are truncated so a log line cannot explode
_secrets: set[str] = set()  # concrete secret values to scrub wherever they appear


def register_secret(value: str | None) -> None:
    """Make :func:`scrub` remove ``value`` from all future log output."""
    # Very short values are skipped: replacing "ab" everywhere would mangle normal text.
    if value and len(value) >= 4:
        _secrets.add(value)


def scrub(text: str) -> str:
    """Replace every registered secret found inside ``text`` with ``***``."""
    for secret in _secrets:
        if secret in text:
            text = text.replace(secret, "***")
    return text


def _sanitize_value(value: Any) -> Any:
    """Make one value safe and JSON-friendly."""
    if value is None or isinstance(value, bool | int | float):
        return value  # numbers/booleans cannot carry secrets
    if isinstance(value, Enum):
        return _sanitize_value(value.value)  # e.g. FailureReason.TIMEOUT -> "TIMEOUT"
    return scrub(str(value))[:_MAX_VALUE_LENGTH]


def sanitize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Redact sensitive field names and scrub secret values from the rest."""
    clean: dict[str, Any] = {}
    for key, value in fields.items():
        lowered = key.lower()
        if any(part in lowered for part in SENSITIVE_KEY_PARTS):
            clean[key] = REDACTED
        else:
            clean[key] = _sanitize_value(value)
    return clean


class RedactingFilter(logging.Filter):
    """Defence in depth: scrub registered secrets from anything logged on our logger."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Scrub secrets from the record message and structured fields, then keep the record."""
        record.msg = scrub(record.getMessage())  # message text
        record.args = None  # args were already merged by getMessage()
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            record.fields = sanitize_fields(fields)  # structured fields
        return True  # True = keep the record


class JsonFormatter(logging.Formatter):
    """Format each log record as ONE JSON object per line (easy for log pipelines)."""

    def format(self, record: logging.LogRecord) -> str:
        """Render one log record as a single-line JSON object."""
        document: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "event": scrub(record.getMessage()),  # a stable snake_case event name
        }
        # setdefault: structured fields can never overwrite the four core keys above.
        for key, value in getattr(record, "fields", {}).items():
            document.setdefault(key, value)
        if record.exc_info and record.exc_info[0] is not None:
            document["error_type"] = record.exc_info[0].__name__  # class name only, no traceback
        return json.dumps(document, default=str, ensure_ascii=False)


def get_logger() -> logging.Logger:
    """The single logger used by the whole package."""
    return logging.getLogger(LOGGER_NAME)


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Emit one structured event. ``event`` is a stable snake_case name; fields are sanitised."""
    if logger.isEnabledFor(level):  # skip the work when this level is switched off
        logger.log(level, event, extra={"fields": sanitize_fields(fields)})


def configure_logging(
    level: str | int = "INFO", *, stream: TextIO | None = None, propagate: bool = False
) -> logging.Logger:
    """Attach a JSON handler to the package logger (safe to call more than once)."""
    logger = get_logger()
    logger.setLevel(level)
    logger.propagate = propagate  # False avoids duplicate lines if the app also configures root
    for handler in logger.handlers:
        if getattr(handler, "_webhook_json", False):
            return logger  # already configured: do not add a second handler
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    handler._webhook_json = True  # type: ignore[attr-defined]  # marker for the check above
    logger.addHandler(handler)
    return logger


# A library must stay silent unless the application opts in via configure_logging().
_logger = get_logger()
if not any(isinstance(h, logging.NullHandler) for h in _logger.handlers):
    _logger.addHandler(logging.NullHandler())
_logger.addFilter(RedactingFilter())
