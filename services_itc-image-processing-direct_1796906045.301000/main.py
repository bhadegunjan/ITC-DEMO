"""
itc-image-processing-direct (asia-south1)
Sends the uploaded images straight to Gemini in ONE call, with no quality checks
(manager point 7). Used to compare speed against itc-image-processing.

Logging (one JSON line per event on stdout, same schema as itc-image-processing):
  api2_gemini_call  one per request   ok | error   (one Gemini call for all images)
  api2_request      one per request   ok | error
Every event carries variant="direct" and validation="none" so the views can compare
this path with the validated path.
Response bodies, status codes and CORS headers are unchanged.
"""
import datetime
import json
import os
import sys
import time
from typing import List

import functions_framework
from google import genai
from google.cloud import storage
from google.genai import types
from pydantic import BaseModel, Field

SERVICE = os.environ.get("K_SERVICE", "itc-image-processing-direct")
VARIANT = "direct"
PROJECT_ID = os.environ.get("PROJECT_ID", "quiet-terminal-422106")
LOCATION = os.environ.get("LOCATION", "global")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Never written to logs.
SENSITIVE_KEYS = {"signed_url", "authorization", "api_key", "token", "password", "email", "phone"}
MAX_TEXT = 300

PROMPT = (
    "Identify all visible food ingredients, produce, dairy, grains, spices, or packaged cooking items "
    "across these images. Return a clean, deduplicated list of singular ingredient names in Title Case. "
    "Ignore non-food objects, plates, countertops, and hands."
)

storage_client = storage.Client(project=PROJECT_ID)
genai_client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION,
    http_options=types.HttpOptions(
        timeout=15000,
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=0.5,
            max_delay=2.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        ),
    ),
)


class ExtractionResult(BaseModel):
    food_items: List[str] = Field(
        default_factory=list,
        description="Deduplicated, singular Title Case list of visible food ingredients and raw grocery items.",
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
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


def _error_code(exc):
    text = str(exc)
    return "RATE_LIMITED" if ("429" in text or "RESOURCE_EXHAUSTED" in text) else "IMAGE_PROCESSING_FAILED"


# ---------------------------------------------------------------------------
# Storage helpers
# ---------------------------------------------------------------------------
def _mime_from_uri(uri: str) -> str:
    ext = uri.rsplit(".", 1)[-1].lower() if "." in uri else "jpg"
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")


def _download_gcs_bytes(uri: str) -> bytes:
    without_scheme = uri[5:]
    bucket_name, blob_name = without_scheme.split("/", 1)
    return storage_client.bucket(bucket_name).blob(blob_name).download_as_bytes()


# ---------------------------------------------------------------------------
# HTTP entry point
# ---------------------------------------------------------------------------
@functions_framework.http
def check_and_extract_images(request):
    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    }
    if request.method == "OPTIONS":
        return ("", 204, headers)

    t0 = time.perf_counter()
    data = request.get_json(silent=True) or {}
    request_id = data.get("request_id", "")
    image_uris = data.get("image_uri", [])
    rid = str(request_id).strip() or None
    image_count = len(image_uris) if isinstance(image_uris, list) else 0

    if not image_uris or not isinstance(image_uris, list):
        log_event("api2_request", "error", severity="WARNING", variant=VARIANT, validation="none",
                  request_id=rid, error_code="INVALID_REQUEST", latency_ms=_ms(t0),
                  image_count=0, reason="image_uri missing or not a list")
        return (
            json.dumps({"request_id": request_id, "status": "error", "error": "Missing image_uri list"}),
            400,
            headers,
        )

    try:
        # Step 1: download the original images from GCS
        t_dl = time.perf_counter()
        parts = [
            types.Part.from_bytes(data=_download_gcs_bytes(uri), mime_type=_mime_from_uri(uri))
            for uri in image_uris
        ]
        gcs_download_ms = _ms(t_dl)
        parts.append(PROMPT)

        # Step 2: one Gemini call for all images
        t_ai = time.perf_counter()
        try:
            response = genai_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=parts,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractionResult,
                    temperature=0.1,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
        except Exception as exc:
            log_event("api2_gemini_call", "error", variant=VARIANT, validation="none",
                      request_id=rid, model=GEMINI_MODEL, image_count=image_count,
                      gcs_download_ms=gcs_download_ms, latency_ms=_ms(t_ai),
                      error_code=_error_code(exc), error_type=type(exc).__name__,
                      error_message=str(exc))
            raise
        gemini_ms = _ms(t_ai)

        usage = response.usage_metadata
        tokens_in = (getattr(usage, "prompt_token_count", None) or 0) if usage else 0
        tokens_out = (getattr(usage, "candidates_token_count", None) or 0) if usage else 0
        tokens_total = (getattr(usage, "total_token_count", None) or (tokens_in + tokens_out)) if usage else 0

        # Step 3: parse and clean the ingredient list
        parsed = json.loads(response.text or "{}")
        items = sorted({item.strip().title() for item in parsed.get("food_items", []) if item.strip()})
        latency_ms = _ms(t0)

        log_event("api2_gemini_call", "ok", variant=VARIANT, validation="none",
                  request_id=rid, model=GEMINI_MODEL, image_count=image_count,
                  gcs_download_ms=gcs_download_ms, latency_ms=gemini_ms,
                  ingredient_count=len(items), tokens_in=tokens_in,
                  tokens_out=tokens_out, tokens_total=tokens_total)
        log_event("api2_request", "ok", variant=VARIANT, validation="none",
                  request_id=rid, latency_ms=latency_ms, image_count=image_count,
                  gcs_download_ms=gcs_download_ms, gemini_ms=gemini_ms,
                  food_item_count=len(items), tokens_total=tokens_total)

        return (
            json.dumps({
                "request_id": request_id,
                "status": "success",
                "latency_ms": latency_ms,
                "sub_timings": {
                    "gcs_download_ms": gcs_download_ms,
                    "gemini_ms": gemini_ms,
                },
                "results": {
                    "food_items": items,
                    "used_images": image_uris,
                    "rejected_images": {},
                },
            }),
            200,
            {**headers, "Content-Type": "application/json"},
        )

    except Exception as exc:
        code = _error_code(exc)
        log_event("api2_request", "error", severity="ERROR", variant=VARIANT, validation="none",
                  request_id=rid, error_code=code, latency_ms=_ms(t0),
                  image_count=image_count, error_type=type(exc).__name__,
                  error_message=str(exc))
        return (
            json.dumps({"request_id": request_id, "status": "error", "error": str(exc)}),
            500,
            {**headers, "Content-Type": "application/json"},
        )