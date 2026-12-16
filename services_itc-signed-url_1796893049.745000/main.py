import datetime
import json
import os
import re
import sys
import time

import functions_framework
import google.auth
from google.auth.transport import requests as auth_requests
from google.cloud import storage
from flask import Request, jsonify


# ============================================================
# CONFIGURATION
# ============================================================

BUCKET_NAME = os.environ.get("BUCKET_NAME", "itc-bucket1")

EXPIRY_MINUTES = int(os.environ.get("SIGNED_URL_EXPIRY_MINUTES", "15"))

MAX_FILES = int(os.environ.get("MAX_FILES_PER_REQUEST", "3"))

SERVICE = os.environ.get("SERVICE_NAME","itc-signed-url")

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")

FILENAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

MAX_LOG_TEXT = 300

SENSITIVE_KEYS = { "signed_url","authorization","api_key","token","secret",
                    "password","email","phone", "webhook_url", "payload",
                    "body","content","recipe", "recipes", "ingredients",
                    "gcs_uri", "image_uri", "object_name","url"}

ALLOWED_MIME_TYPES = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp"
}


# ============================================================
# CLIENT INITIALIZATION
# ============================================================

_storage_client = None
_credentials = None
_auth_request = auth_requests.Request()


def _get_storage_client():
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
    sa_email = getattr(_credentials,
        "service_account_email",
        None)

    if not sa_email:
        raise RuntimeError(
            "Missing service_account_email on runtime credentials."
        )

    return sa_email, _credentials.token


# ============================================================
# COMMON LOGGING UTILITY
# ============================================================

def _sanitize_log_value(key, value, depth=0):
    """
    Remove sensitive values and limit the size of log fields.
    Supports nested dictionaries and lists.
    """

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
            str(k): _sanitize_log_value(
                str(k),
                v,
                depth + 1
            )
            for k, v in list(value.items())[:20]
        }

    if isinstance(value, (list, tuple)):

        return [
            _sanitize_log_value(
                key,
                item,
                depth + 1
            )
            for item in value[:20]
        ]

    if isinstance(value, str):

        # Redact common credential patterns.
        value = re.sub(
            r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+",
            r"\1[REDACTED]",
            value
        )

        return value[:MAX_LOG_TEXT]

    if isinstance(value, bytes):
        return "[BINARY_DATA_OMITTED]"

    if value is None or isinstance(value, (int, float, bool)):
        return value

    return str(value)[:MAX_LOG_TEXT]


def log_event(
    stage,
    status,
    *,
    severity=None,
    request_id=None,
    error_code=None,
    error_type=None,
    latency_ms=None,
    message=None,
    **fields
):
    """
    Write one standardized JSON event to stdout.

    Logging failures must never interrupt application processing.
    """

    try:

        severity = severity or {
            "ok": "INFO",
            "partial": "WARNING",
            "error": "ERROR"
        }.get(status, "INFO")

        latency_ms = (
            round(latency_ms, 1)
            if latency_ms is not None
            else None
        )

        event = {
            "log_type": "itc_event",
            "severity": severity,

            "ts": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),

            "service": SERVICE,
            "request_id": request_id,

            "stage": stage,
            "step": stage,

            "status": status,

            "error_code": error_code,
            "error_type": error_type,

            "latency_ms": latency_ms,
            "duration_ms": latency_ms,

            "message": _sanitize_log_value(
                "message",
                message or (
                    f"{stage} completed with status {status}"
                )
            )
        }

        # Add API-specific fields.
        for key, value in fields.items():

            normalized_key = str(key).lower()

            if normalized_key not in event:
                event[str(key)] = _sanitize_log_value(
                    str(key),
                    value
                )

        # Remove fields with None values.
        event = {
            key: value
            for key, value in event.items()
            if value is not None
        }

        sys.stdout.write(
            json.dumps(
                event,
                ensure_ascii=False,
                default=str
            ) + "\n"
        )

        sys.stdout.flush()

    except Exception:
        # Never allow logging errors to affect API processing.
        pass


# ============================================================
# VALIDATION
# ============================================================

def _validate_request_id(request_id):

    if not isinstance(request_id, str):
        raise ValueError("request_id must be a string.")

    request_id = request_id.strip()

    if not REQUEST_ID_PATTERN.fullmatch(request_id):
        raise ValueError("Invalid request_id format.")

    return request_id


def _validate_filename(filename):

    if not isinstance(filename, str):
        raise ValueError("Each filename must be a string.")

    filename = filename.strip()

    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or not FILENAME_PATTERN.fullmatch(filename)
    ):
        raise ValueError("Invalid filename format.")

    if "." not in filename:
        raise ValueError("Filename extension is required.")

    extension = filename.rsplit(".", 1)[-1].lower()

    if extension not in ALLOWED_MIME_TYPES:
        raise ValueError(
            "Unsupported file extension. "
            "Allowed formats: jpg, jpeg, png, webp."
        )

    return filename, ALLOWED_MIME_TYPES[extension]


def _validate_files(files):

    if not isinstance(files, list) or not files:
        raise ValueError("files must be a non-empty list.")

    if len(files) > MAX_FILES:
        raise ValueError(
            f"Maximum {MAX_FILES} files allowed per request."
        )

    validated_files = []

    seen_names = set()

    for filename in files:

        clean_name, mime_type = _validate_filename(filename)

        if clean_name.lower() in seen_names:
            raise ValueError("Duplicate filenames are not allowed.")

        seen_names.add(clean_name.lower())

        validated_files.append(
            (clean_name, mime_type)
        )

    return validated_files


# ============================================================
# RESPONSE HELPER
# ============================================================

def _error_response(
    request_id,
    code,
    message,
    status_code=400,
    headers=None
):

    response = jsonify({
        "request_id": request_id,
        "status": "error",
        "error": {
            "code": code,
            "message": message
        }
    })

    return response, status_code, headers or {}


def _ms(start):

    return round(
        (time.perf_counter() - start) * 1000,
        1
    )


# ============================================================
# API 1: GENERATE GCS SIGNED URLS
# ============================================================

@functions_framework.http
def generate_presigned_urls(request: Request):

    start_time = time.perf_counter()

    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type"
    }

    # --------------------------------------------------------
    # CORS PREFLIGHT
    # --------------------------------------------------------

    if request.method == "OPTIONS":
        return ("", 204, headers)

    # --------------------------------------------------------
    # METHOD VALIDATION
    # --------------------------------------------------------

    if request.method != "POST":

        log_event(
            stage="api1_signed_urls",
            status="error",
            severity="WARNING",
            error_code="METHOD_NOT_ALLOWED",
            latency_ms=_ms(start_time),
            message="Only POST requests are supported."
        )

        return _error_response(
            "unknown",
            "METHOD_NOT_ALLOWED",
            "Only POST requests are supported.",
            405,
            headers
        )

    # --------------------------------------------------------
    # READ REQUEST
    # --------------------------------------------------------

    payload = request.get_json(silent=True)

    if not isinstance(payload, dict):

        log_event(
            stage="api1_signed_urls",
            status="error",
            severity="WARNING",
            error_code="INVALID_REQUEST",
            latency_ms=_ms(start_time),
            message="Invalid JSON request body."
        )

        return _error_response(
            "unknown",
            "INVALID_REQUEST",
            "Request body must be a valid JSON object.",
            400,
            headers
        )

    raw_request_id = payload.get("request_id")

    request_id = (
        raw_request_id.strip()
        if isinstance(raw_request_id, str)
        else None
    )

    files = payload.get("files")

    file_count = (
        len(files)
        if isinstance(files, list)
        else 0
    )

    # --------------------------------------------------------
    # REQUEST RECEIVED LOG
    # --------------------------------------------------------

    log_event(
        stage="request_received",
        status="ok",
        request_id=request_id,
        latency_ms=_ms(start_time),
        message="API 1 request received.",
        file_count=file_count,
        upload_count=0,
        max_files=MAX_FILES
    )

    # --------------------------------------------------------
    # REQUEST VALIDATION
    # --------------------------------------------------------

    try:

        request_id = _validate_request_id(raw_request_id)

        validated_files = _validate_files(files)

    except ValueError as exc:

        log_event(
            stage="request_validation",
            status="error",
            severity="WARNING",
            request_id=request_id,
            error_code="INVALID_REQUEST",
            latency_ms=_ms(start_time),
            message="API 1 request validation failed.",
            reason=str(exc),
            file_count=file_count,
            max_files=MAX_FILES
        )

        return _error_response(
            request_id or "unknown",
            "INVALID_REQUEST",
            str(exc),
            400,
            headers
        )

    # --------------------------------------------------------
    # VALIDATION SUCCESS LOG
    # --------------------------------------------------------

    log_event(
        stage="request_validated",
        status="ok",
        request_id=request_id,
        latency_ms=_ms(start_time),
        message="API 1 request validation completed.",
        file_count=file_count,
        max_files=MAX_FILES
    )

    # --------------------------------------------------------
    # GENERATE SIGNED URLS
    # --------------------------------------------------------

    signing_start = time.perf_counter()

    try:

        sa_email, access_token = _get_signing_credentials()

        bucket = _get_storage_client().bucket(BUCKET_NAME)

        uploads = []

        for clean_name, mime_type in validated_files:

            blob_path = f"{request_id}/{clean_name}"

            blob = bucket.blob(blob_path)

            signed_url = blob.generate_signed_url(
                version="v4",
                expiration=datetime.timedelta(
                    minutes=EXPIRY_MINUTES
                ),
                method="PUT",
                content_type=mime_type,
                service_account_email=sa_email,
                access_token=access_token
            )

            uploads.append({
                "filename": clean_name,
                "signed_url": signed_url,
                "gcs_uri": f"gs://{BUCKET_NAME}/{blob_path}"
            })

        signing_ms = _ms(signing_start)

        total_latency_ms = _ms(start_time)

        # ----------------------------------------------------
        # SIGNED URL GENERATION LOG
        # ----------------------------------------------------

        log_event(
            stage="signed_urls_generated",
            status="ok",
            request_id=request_id,
            latency_ms=total_latency_ms,
            message="Signed URLs generated successfully.",
            file_count=file_count,
            upload_count=len(uploads),
            signing_ms=signing_ms,
            max_files=MAX_FILES
        )

        # ----------------------------------------------------
        # REQUEST COMPLETED LOG
        # ----------------------------------------------------

        log_event(
            stage="request_completed",
            status="ok",
            request_id=request_id,
            latency_ms=total_latency_ms,
            message="API 1 request completed successfully.",
            file_count=file_count,
            upload_count=len(uploads),
            signing_ms=signing_ms,
            max_files=MAX_FILES
        )

        # ----------------------------------------------------
        # SUCCESS RESPONSE
        # ----------------------------------------------------

        return jsonify({
            "request_id": request_id,
            "uploads": uploads
        }), 200, headers

    # --------------------------------------------------------
    # SIGNED URL GENERATION FAILURE
    # --------------------------------------------------------

    except Exception as exc:

        log_event(
            stage="signed_url_generation",
            status="error",
            severity="ERROR",
            request_id=request_id,
            error_code="SIGNED_URL_GENERATION_FAILED",
            error_type=type(exc).__name__,
            latency_ms=_ms(start_time),
            message="Failed to generate signed URLs.",
            file_count=file_count,
            upload_count=0,
            signing_ms=_ms(signing_start),
            max_files=MAX_FILES
        )

        return _error_response(
            request_id,
            "SIGNED_URL_GENERATION_FAILED",
            "Unable to generate upload URLs at this time.",
            500,
            headers
        )




# import datetime
# import json
# import logging
# import os
# import re
# import sys
# import time
# import functions_framework
# from flask import Request, jsonify
# import google.auth
# from google.auth.transport import requests as auth_requests
# from google.cloud import storage

# logging.basicConfig(level=logging.INFO, format="%(message)s")
# logger = logging.getLogger("itc-presigned-url")

# BUCKET_NAME = os.environ.get("BUCKET_NAME", "itc-bucket1")
# EXPIRY_MINUTES = int(os.environ.get("SIGNED_URL_EXPIRY_MINUTES", "15"))
# MAX_FILES = int(os.environ.get("MAX_FILES_PER_REQUEST", "3"))

# SERVICE = os.environ.get("K_SERVICE", "itc-signed-url")
# REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
# SENSITIVE_KEYS = {"signed_url", "authorization", "api_key", "token", "password", "email", "phone"}
# MAX_TEXT = 300

# ALLOWED_MIME_TYPES = {
#     "jpg": "image/jpeg",
#     "jpeg": "image/jpeg",
#     "png": "image/png",
#     "webp": "image/webp",
# }

# _storage_client = None
# _credentials = None
# _auth_request = auth_requests.Request()


# def _get_storage_client() -> storage.Client:
#     global _storage_client
#     if _storage_client is None:
#         _storage_client = storage.Client()
#     return _storage_client


# def _get_signing_credentials():
#     global _credentials
#     if _credentials is None:
#         _credentials, _ = google.auth.default()
#     if not _credentials.valid or not _credentials.token:
#         _credentials.refresh(_auth_request)
#     sa_email = getattr(_credentials, "service_account_email", None)
#     if not sa_email:
#         raise RuntimeError("Missing service_account_email on runtime credentials.")
#     return sa_email, _credentials.token


# def _error_response(request_id: str, code: str, message: str, status_code: int = 400):
#     return (
#         jsonify({
#             "request_id": request_id,
#             "status": "error",
#             "error": {"code": code, "message": message},
#         }),
#         status_code,
#     )


# def log_event(stage, status, *, severity=None, request_id=None, error_code=None,
#               latency_ms=None, **fields):
#     """Write one JSON line to stdout. Never raises, so logging cannot break a response."""
#     try:
#         event = {
#             "log_type": "itc_event",
#             "severity": severity or ("ERROR" if status == "error" else "INFO"),
#             "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
#             "service": SERVICE,
#             "request_id": request_id,
#             "stage": stage,
#             "status": status,
#             "error_code": error_code,
#             "latency_ms": latency_ms,
#         }
#         for key, value in fields.items():
#             if key in SENSITIVE_KEYS:
#                 continue
#             if isinstance(value, str) and len(value) > MAX_TEXT:
#                 value = value[:MAX_TEXT] + "..."
#             event[key] = value
#         event = {k: v for k, v in event.items() if v is not None}
#         sys.stdout.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
#         sys.stdout.flush()
#     except Exception:
#         pass


# def _ms(start):
#     return round((time.perf_counter() - start) * 1000, 1)


# def _sanitize_filename(filename: str):
#     clean = re.sub(r"[^a-zA-Z0-9._-]", "_", filename.strip())
#     if not clean or "." not in clean:
#         raise ValueError(f"Invalid filename format: {filename}")
#     ext = clean.rsplit(".", 1)[-1].lower()
#     if ext not in ALLOWED_MIME_TYPES:
#         raise ValueError(f"Unsupported file extension '.{ext}'. Allowed: jpg, jpeg, png, webp.")
#     return clean, ALLOWED_MIME_TYPES[ext]


# @functions_framework.http
# def generate_presigned_urls(request: Request):
#     """HTTP Cloud Function for API 1: Generate V4 GCS Signed URLs."""
#     start_time = time.perf_counter()

#     if request.method == "OPTIONS":
#         return ("", 204, {
#             "Access-Control-Allow-Origin": "*",
#             "Access-Control-Allow-Methods": "POST, OPTIONS",
#             "Access-Control-Allow-Headers": "Content-Type",
#         })

#     headers = {"Access-Control-Allow-Origin": "*"}
#     payload = request.get_json(silent=True) or {}
#     request_id = str(payload.get("request_id") or "").strip()
#     files = payload.get("files")
#     file_count = len(files) if isinstance(files, list) else 0

#     if not REQUEST_ID_PATTERN.match(request_id) or file_count == 0:
#         log_event("api1_signed_urls", "error", severity="WARNING",
#                   request_id=request_id or None, error_code="INVALID_REQUEST",
#                   latency_ms=_ms(start_time),
#                   reason="request_id missing or invalid, or files missing")
#         resp, status = _error_response(
#             request_id or "unknown",
#             "INVALID_REQUEST",
#             "Invalid request payload. Ensure request_id and files are provided.",
#         )
#         return resp, status, headers

#     if file_count > MAX_FILES:
#         log_event("api1_signed_urls", "error", severity="WARNING",
#                   request_id=request_id, error_code="INVALID_REQUEST",
#                   latency_ms=_ms(start_time), file_count=file_count,
#                   max_files=MAX_FILES, reason="too many files")
#         resp, status = _error_response(
#             request_id,
#             "INVALID_REQUEST",
#             f"Maximum {MAX_FILES} files allowed per request.",
#         )
#         return resp, status, headers

#     sign_start = time.perf_counter()
#     try:
#         sa_email, access_token = _get_signing_credentials()
#         bucket = _get_storage_client().bucket(BUCKET_NAME)
#         uploads = []

#         for raw_name in files:
#             clean_name, mime_type = _sanitize_filename(str(raw_name))
#             blob_path = f"{request_id}/{clean_name}"
#             blob = bucket.blob(blob_path)

#             signed_url = blob.generate_signed_url(
#                 version="v4",
#                 expiration=datetime.timedelta(minutes=EXPIRY_MINUTES),
#                 method="PUT",
#                 content_type=mime_type,
#                 service_account_email=sa_email,
#                 access_token=access_token,
#             )
#             uploads.append({
#                 "filename": clean_name,
#                 "signed_url": signed_url,
#                 "gcs_uri": f"gs://{BUCKET_NAME}/{blob_path}",
#             })

#         log_event("api1_signed_urls", "ok", request_id=request_id,
#                   latency_ms=_ms(start_time), signing_ms=_ms(sign_start),
#                   file_count=file_count, upload_count=len(uploads))
#         return jsonify({"request_id": request_id, "uploads": uploads}), 200, headers

#     except ValueError as ve:
#         log_event("api1_signed_urls", "error", severity="WARNING",
#                   request_id=request_id, error_code="INVALID_REQUEST",
#                   latency_ms=_ms(start_time), file_count=file_count, reason=str(ve))
#         resp, status = _error_response(request_id, "INVALID_REQUEST", str(ve))
#         return resp, status, headers

#     except Exception as exc:
#         log_event("api1_signed_urls", "error", severity="ERROR",
#                   request_id=request_id, error_code="SIGNED_URL_GENERATION_FAILED",
#                   latency_ms=_ms(start_time), signing_ms=_ms(sign_start),
#                   file_count=file_count, error_type=type(exc).__name__,
#                   error_message=str(exc))
#         resp, status = _error_response(
#             request_id,
#             "SIGNED_URL_GENERATION_FAILED",
#             "Unable to generate upload URLs at this time.",
#         )
#         return resp, status, headers
