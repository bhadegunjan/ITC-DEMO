"""
Logging for itc-recipe-fetch and itc-recipe-generate.

Every call writes ONE JSON line to stdout, in the schema used by all services:
  log_type, severity, ts, service, request_id, stage, status, latency_ms, message, + fields

The old names are kept next to the new ones (step = stage, duration_ms = latency_ms), so the
existing Cloud Logging filters and tests/timing_test.py keep working.

Call sites do not change:
    logger.info(request_id, step, message, **fields)
    logger.warning(request_id, step, message, exc=False, **fields)
    logger.error(request_id, step, message, exc=False, **fields)
    logger.timing(request_id, step, duration_ms, **fields)
    with logger.timed(request_id, step, **fields): ...

status comes from the level unless the call passes status=...
    INFO -> ok, WARNING -> partial, ERROR -> error
severity is the level name, so only ERROR lines trigger the email alert.
Locally (LOCAL_MODE=true) lines are readable text instead of JSON.
"""
import json
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from shared import config

SERVICE = os.environ.get("K_SERVICE", "local")      # set automatically by Cloud Run
MAX_TEXT = 300
# Field names whose values never reach the logs (recipe content, tokens, URLs, ...)
SENSITIVE_KEYS = {
    "recipe", "recipes", "body", "payload", "content", "signed_url", "authorization",
    "api_key", "token", "secret", "password", "email", "phone", "webhook_url",
}
_STATUS_BY_LEVEL = {logging.ERROR: "error", logging.WARNING: "partial"}
_log = logging.getLogger("itc_events")
_file_lock = threading.Lock()


def _clip(value):
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + "..."
    return value


def _has_exception(record):
    # exc=True outside an except block gives (None, None, None): nothing to report
    return bool(record.exc_info and record.exc_info[0] is not None)


class _JsonFormatter(logging.Formatter):
    def format(self, record):
        try:
            fields = dict(getattr(record, "fields", None) or {})
            status = fields.pop("status", None) or _STATUS_BY_LEVEL.get(record.levelno, "ok")
            if "duration_ms" in fields:
                fields["latency_ms"] = fields["duration_ms"]     # keep duration_ms too
            step = getattr(record, "step", None)
            entry = {
                "log_type": "itc_event",
                "severity": record.levelname,
                "ts": datetime.now(timezone.utc).isoformat(),
                "service": SERVICE,
                "request_id": getattr(record, "request_id", None),
                "stage": step,
                "step": step,                                    # old name, used by existing filters
                "status": status,
                "message": record.getMessage(),
            }
            entry.update({k: _clip(v) for k, v in fields.items() if k not in SENSITIVE_KEYS})
            if _has_exception(record):
                # type and short message only: full tracebacks can contain URLs and headers
                entry["error_type"] = record.exc_info[0].__name__
                entry["error_message"] = _clip(str(record.exc_info[1]))
            return json.dumps({k: v for k, v in entry.items() if v is not None},
                              ensure_ascii=False, default=str)
        except Exception as problem:
            # A formatting problem must not reach stderr (Cloud Run labels stderr lines as ERROR)
            return json.dumps({"log_type": "itc_event", "severity": "WARNING", "service": SERVICE,
                               "stage": "logger", "status": "partial",
                               "message": f"log line dropped: {type(problem).__name__}"})


class _TextFormatter(logging.Formatter):
    """Readable lines for local runs (LOCAL_MODE=true)."""

    def format(self, record):
        fields = getattr(record, "fields", None) or {}
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        line = (f"{record.levelname:<7} [{getattr(record, 'request_id', '-')}] "
                f"{getattr(record, 'step', '-')}: {record.getMessage()} {extra}").rstrip()
        if _has_exception(record):
            line += f" error={record.exc_info[0].__name__}: {_clip(str(record.exc_info[1]))}"
        return line


def _setup():
    if _log.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_TextFormatter() if config.LOCAL_MODE else _JsonFormatter())
    _log.addHandler(handler)
    _log.setLevel(config.LOG_LEVEL)
    _log.propagate = False


_setup()


def _write(level, request_id, step, message, exc=False, **fields):
    _log.log(level, message, exc_info=exc,
             extra={"request_id": request_id, "step": step, "fields": fields})


def info(request_id, step, message, **fields):
    _write(logging.INFO, request_id, step, message, **fields)


def warning(request_id, step, message, exc=False, **fields):
    _write(logging.WARNING, request_id, step, message, exc=exc, **fields)


def error(request_id, step, message, exc=False, **fields):
    """exc=True adds error_type and error_message from the current exception."""
    _write(logging.ERROR, request_id, step, message, exc=exc, **fields)


def timing(request_id, step, duration_ms, **fields):
    """One timed step. The message is always TIMING; the duration is stored as
    duration_ms and latency_ms. Local testing: also appended to TIMING_FILE if set."""
    duration_ms = round(duration_ms, 1)
    info(request_id, step, "TIMING", duration_ms=duration_ms, **fields)
    if config.TIMING_FILE:      # local testing only
        line = json.dumps({"request_id": request_id, "step": step, "duration_ms": duration_ms,
                           "at": time.time(), **fields}, default=str)
        try:      # timing must never break a request
            os.makedirs(os.path.dirname(config.TIMING_FILE) or ".", exist_ok=True)
            with _file_lock, open(config.TIMING_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


@contextmanager
def timed(request_id, step, **fields):
    """Time a block. If the block raises, the timing line gets status=error, then the error propagates."""
    start = time.perf_counter()
    try:
        yield
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        timing(request_id, step, elapsed,
               **{**fields, "status": "error", "error_type": type(exc).__name__})
        raise
    timing(request_id, step, (time.perf_counter() - start) * 1000, **fields)