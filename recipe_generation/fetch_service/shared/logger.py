"""
Shared structured JSON logging for itc-recipe-fetch and itc-recipe-generate.

Compatible call signatures:
    logger.info(request_id, stage, message, **fields)
    logger.warning(request_id, stage, message, exc=False, **fields)
    logger.error(request_id, stage, message, exc=False, **fields)
    logger.timing(request_id, stage, duration_ms, **fields)
    with logger.timed(request_id, stage, **fields): ...

Every Cloud Run log line uses the common ITC schema. The original journey
request_id is retained; batch_id is an additional field for round-level work.
"""
import json
import logging
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from shared import config

SERVICE = (
    os.environ.get("SERVICE_NAME")
    or os.environ.get("K_SERVICE")
    or "local"
)

MAX_TEXT = 300

SENSITIVE_KEYS = {
    "recipe", "recipes", "body", "payload", "content",
    "ingredients", "signed_url", "authorization", "api_key",
    "token", "secret", "password", "email", "phone",
    "webhook_url", "url", "gcs_uri", "image_uri",
    "object_name", "headers", "request_headers",
    "items", "shown_titles", "exclude_titles",
}

_STATUS_BY_LEVEL = {
    logging.ERROR: "error",
    logging.WARNING: "partial",
}

_STATUS_NORMALIZATION = {
    "success": "ok",
    "complete": "ok",
    "completed": "ok",
    "partial_success": "partial",
    "failed": "error",
}

_RESERVED_FIELDS = {
    "log_type", "severity", "ts", "service", "request_id",
    "stage", "step", "status", "message",
}

_log = logging.getLogger("itc_events")
_file_lock = threading.Lock()


def _sanitize_value(key, value, depth=0):
    """Redact sensitive fields recursively and remove common credential patterns."""
    normalized_key = str(key).lower()

    if (
        normalized_key in SENSITIVE_KEYS
        or normalized_key.endswith("_token")
        or normalized_key.endswith("_secret")
        or normalized_key.endswith("_url")
        or normalized_key.endswith("_uri")
    ):
        return "[REDACTED]"

    if depth > 3:
        return "[NESTED_VALUE_OMITTED]"

    if isinstance(value, dict):
        return {
            str(k): _sanitize_value(str(k), v, depth + 1)
            for k, v in list(value.items())[:20]
        }

    if isinstance(value, (list, tuple)):
        return [
            _sanitize_value(key, item, depth + 1)
            for item in value[:20]
        ]

    if isinstance(value, str):
        value = re.sub(
            r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+",
            r"\1[REDACTED]",
            value,
        )
        value = re.sub(
            r"gs://[^\s\"']+",
            "[GCS_URI_REDACTED]",
            value,
        )
        value = re.sub(
            r"https?://[^\s\"']+",
            "[URL_REDACTED]",
            value,
        )
        if len(value) > MAX_TEXT:
            value = value[:MAX_TEXT] + "..."
        return value

    if isinstance(value, bytes):
        return "[BINARY_DATA_OMITTED]"

    if value is None or isinstance(value, (int, float, bool)):
        return value

    return str(value)[:MAX_TEXT]


def _has_exception(record):
    return bool(record.exc_info and record.exc_info[0] is not None)


class _JsonFormatter(logging.Formatter):
    def format(self, record):
        try:
            fields = dict(getattr(record, "fields", None) or {})

            raw_status = fields.pop("status", None)
            status = raw_status or _STATUS_BY_LEVEL.get(
                record.levelno, "ok"
            )
            status = _STATUS_NORMALIZATION.get(status, status)

            stage = getattr(record, "step", None)

            latency_ms = fields.get("latency_ms")
            if latency_ms is None:
                latency_ms = fields.get("duration_ms")

            if latency_ms is not None:
                try:
                    latency_ms = round(float(latency_ms), 1)
                except (TypeError, ValueError):
                    latency_ms = None

            message = _sanitize_value("message", record.getMessage())

            severity = record.levelname
            if status == "error" and record.levelno < logging.ERROR:
                severity = "ERROR"
            elif status == "partial" and record.levelno < logging.WARNING:
                severity = "WARNING"

            entry = {
                "log_type": "itc_event",
                "severity": severity,
                "ts": datetime.now(timezone.utc).isoformat(),
                "service": SERVICE,
                "request_id": getattr(record, "request_id", None),
                "stage": stage,
                "step": stage,
                "status": status,
                "latency_ms": latency_ms,
                "duration_ms": latency_ms,
                "message": message,
            }

            # Add only non-reserved fields. Prevent call sites from overriding
            # the common schema or inserting a second request_id/stage.
            for key, value in fields.items():
                if str(key).lower() not in _RESERVED_FIELDS:
                    entry[str(key)] = _sanitize_value(str(key), value)

            if _has_exception(record):
                entry["error_type"] = record.exc_info[0].__name__
                entry["error_message"] = _sanitize_value(
                    "error_message",
                    str(record.exc_info[1]),
                )

            return json.dumps(
                {k: v for k, v in entry.items() if v is not None},
                ensure_ascii=False,
                default=str,
            )

        except Exception as problem:
            # Avoid stderr: Cloud Run may classify stderr output as ERROR.
            return json.dumps({
                "log_type": "itc_event",
                "severity": "WARNING",
                "ts": datetime.now(timezone.utc).isoformat(),
                "service": SERVICE,
                "stage": "logger",
                "step": "logger",
                "status": "partial",
                "message": f"log formatting failed: {type(problem).__name__}",
            })


def _setup():
    if _log.handlers:
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())

    _log.addHandler(handler)
    _log.setLevel(config.LOG_LEVEL)
    _log.propagate = False


_setup()


def _write(level, request_id, step, message, exc=False, **fields):
    _log.log(
        level,
        message,
        exc_info=exc,
        extra={
            "request_id": request_id,
            "step": step,
            "fields": fields,
        },
    )


def info(request_id, step, message, **fields):
    _write(logging.INFO, request_id, step, message, **fields)


def warning(request_id, step, message, exc=False, **fields):
    _write(logging.WARNING, request_id, step, message, exc=exc, **fields)


def error(request_id, step, message, exc=False, **fields):
    _write(logging.ERROR, request_id, step, message, exc=exc, **fields)


def timing(request_id, step, duration_ms, **fields):
    duration_ms = round(float(duration_ms), 1)

    info(
        request_id,
        step,
        "TIMING",
        duration_ms=duration_ms,
        **fields,
    )

    if config.TIMING_FILE:
        line = json.dumps({
            "request_id": request_id,
            "step": step,
            "duration_ms": duration_ms,
            "at": time.time(),
            **fields,
        }, default=str)

        try:
            os.makedirs(
                os.path.dirname(config.TIMING_FILE) or ".",
                exist_ok=True,
            )
            with _file_lock, open(
                config.TIMING_FILE, "a", encoding="utf-8"
            ) as f:
                f.write(line + "\n")
        except OSError:
            pass


@contextmanager
def timed(request_id, step, **fields):
    start = time.perf_counter()

    try:
        yield
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        timing(
            request_id,
            step,
            elapsed,
            **{**fields, "status": "error", "error_type": type(exc).__name__},
        )
        raise

    timing(
        request_id,
        step,
        (time.perf_counter() - start) * 1000,
        **fields,
    )
