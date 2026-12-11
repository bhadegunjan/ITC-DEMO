import datetime
import json
import logging
import os
import re
import sys
import time
import functions_framework
from flask import Request, jsonify
import google.auth
from google.auth.transport import requests as auth_requests
from google.cloud import storage

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("itc-presigned-url")

BUCKET_NAME = os.environ.get("BUCKET_NAME", "itc-bucket1")
EXPIRY_MINUTES = int(os.environ.get("SIGNED_URL_EXPIRY_MINUTES", "15"))
MAX_FILES = int(os.environ.get("MAX_FILES_PER_REQUEST", "3"))

SERVICE = os.environ.get("K_SERVICE", "itc-signed-url")
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
SENSITIVE_KEYS = {"signed_url", "authorization", "api_key", "token", "password", "email", "phone"}
MAX_TEXT = 300

ALLOWED_MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}

_storage_client = None
_credentials = None
_auth_request = auth_requests.Request()


def _get_storage_client() -> storage.Client:
    global _storage_client
    if _storage_client is None:
        _storage_client = storage.Client()
    return _storage_client


def _get_signing_credentials():
    global _credentials
    if _credentials is None:
        _credentials, _ = google.auth.default()
    if not _credentials.valid or not _credentials.token:
        _credentials.refresh(_auth_request)
    sa_email = getattr(_credentials, "service_account_email", None)
    if not sa_email:
        raise RuntimeError("Missing service_account_email on runtime credentials.")
    return sa_email, _credentials.token


def _error_response(request_id: str, code: str, message: str, status_code: int = 400):
    return (
        jsonify({
            "request_id": request_id,
            "status": "error",
            "error": {"code": code, "message": message},
        }),
        status_code,
    )


def log_event(stage, status, *, severity=None, request_id=None, error_code=None,
              latency_ms=None, **fields):
    """Write one JSON line to stdout. Never raises, so logging cannot break a response."""
    try:
        event = {
            "log_type": "itc_event",
            "severity": severity or ("ERROR" if status == "error" else "INFO"),
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "service": SERVICE,
            "request_id": request_id,
            "stage": stage,
            "status": status,
            "error_code": error_code,
            "latency_ms": latency_ms,
        }
        for key, value in fields.items():
            if key in SENSITIVE_KEYS:
                continue
            if isinstance(value, str) and len(value) > MAX_TEXT:
                value = value[:MAX_TEXT] + "..."
            event[key] = value
        event = {k: v for k, v in event.items() if v is not None}
        sys.stdout.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _ms(start):
    return round((time.perf_counter() - start) * 1000, 1)


def _sanitize_filename(filename: str):
    clean = re.sub(r"[^a-zA-Z0-9._-]", "_", filename.strip())
    if not clean or "." not in clean:
        raise ValueError(f"Invalid filename format: {filename}")
    ext = clean.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_MIME_TYPES:
        raise ValueError(f"Unsupported file extension '.{ext}'. Allowed: jpg, jpeg, png, webp.")
    return clean, ALLOWED_MIME_TYPES[ext]


@functions_framework.http
def generate_presigned_urls(request: Request):
    """HTTP Cloud Function for API 1: Generate V4 GCS Signed URLs."""
    start_time = time.perf_counter()

    if request.method == "OPTIONS":
        return ("", 204, {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        })

    headers = {"Access-Control-Allow-Origin": "*"}
    payload = request.get_json(silent=True) or {}
    request_id = str(payload.get("request_id") or "").strip()
    files = payload.get("files")
    file_count = len(files) if isinstance(files, list) else 0

    if not REQUEST_ID_PATTERN.match(request_id) or file_count == 0:
        log_event("api1_signed_urls", "error", severity="WARNING",
                  request_id=request_id or None, error_code="INVALID_REQUEST",
                  latency_ms=_ms(start_time),
                  reason="request_id missing or invalid, or files missing")
        resp, status = _error_response(
            request_id or "unknown",
            "INVALID_REQUEST",
            "Invalid request payload. Ensure request_id and files are provided.",
        )
        return resp, status, headers

    if file_count > MAX_FILES:
        log_event("api1_signed_urls", "error", severity="WARNING",
                  request_id=request_id, error_code="INVALID_REQUEST",
                  latency_ms=_ms(start_time), file_count=file_count,
                  max_files=MAX_FILES, reason="too many files")
        resp, status = _error_response(
            request_id,
            "INVALID_REQUEST",
            f"Maximum {MAX_FILES} files allowed per request.",
        )
        return resp, status, headers

    sign_start = time.perf_counter()
    try:
        sa_email, access_token = _get_signing_credentials()
        bucket = _get_storage_client().bucket(BUCKET_NAME)
        uploads = []

        for raw_name in files:
            clean_name, mime_type = _sanitize_filename(str(raw_name))
            blob_path = f"{request_id}/{clean_name}"
            blob = bucket.blob(blob_path)

            signed_url = blob.generate_signed_url(
                version="v4",
                expiration=datetime.timedelta(minutes=EXPIRY_MINUTES),
                method="PUT",
                content_type=mime_type,
                service_account_email=sa_email,
                access_token=access_token,
            )
            uploads.append({
                "filename": clean_name,
                "signed_url": signed_url,
                "gcs_uri": f"gs://{BUCKET_NAME}/{blob_path}",
            })

        log_event("api1_signed_urls", "ok", request_id=request_id,
                  latency_ms=_ms(start_time), signing_ms=_ms(sign_start),
                  file_count=file_count, upload_count=len(uploads))
        return jsonify({"request_id": request_id, "uploads": uploads}), 200, headers

    except ValueError as ve:
        log_event("api1_signed_urls", "error", severity="WARNING",
                  request_id=request_id, error_code="INVALID_REQUEST",
                  latency_ms=_ms(start_time), file_count=file_count, reason=str(ve))
        resp, status = _error_response(request_id, "INVALID_REQUEST", str(ve))
        return resp, status, headers

    except Exception as exc:
        log_event("api1_signed_urls", "error", severity="ERROR",
                  request_id=request_id, error_code="SIGNED_URL_GENERATION_FAILED",
                  latency_ms=_ms(start_time), signing_ms=_ms(sign_start),
                  file_count=file_count, error_type=type(exc).__name__,
                  error_message=str(exc))
        resp, status = _error_response(
            request_id,
            "SIGNED_URL_GENERATION_FAILED",
            "Unable to generate upload URLs at this time.",
        )
        return resp, status, headers