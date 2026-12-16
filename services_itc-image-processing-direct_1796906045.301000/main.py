"""
itc-image-processing-direct (asia-south1)
Validates uploaded GCS images (integrity, blank/exposure, Laplacian blur) locally
using Pillow + NumPy, then sends valid images to Gemini in ONE structured call
for food detection and ingredient extraction.

Logging (one JSON line per event on stdout):
  api2_validation   one per request   ok | error   (local pixel/blur gate timing)
  api2_gemini_call  one per request   ok | error   (single Gemini call for valid images)
  api2_request      one per request   ok | error
"""
import datetime
import io
import json
import os
import sys
import time
from typing import List

import functions_framework
from google import genai
from google.cloud import storage
from google.genai import types
import numpy as np
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

SERVICE = os.environ.get("K_SERVICE", "itc-image-processing-direct")
VARIANT = "direct"
VALIDATION_MODE = "pillow_laplacian_plus_gemini"
PROJECT_ID = os.environ.get("PROJECT_ID", "quiet-terminal-422106")
LOCATION = os.environ.get("LOCATION", "global")
BUCKET_NAME = os.environ.get("BUCKET_NAME", "itc-bucket1")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
BLUR_THRESHOLD = float(os.environ.get("BLUR_THRESHOLD", "35.0"))

# Never written to logs.
SENSITIVE_KEYS = {"signed_url", "authorization", "api_key", "token", "password", "email", "phone"}
MAX_TEXT = 300

PROMPT = (
    "You are inspecting kitchen/grocery photos numbered 0 to N-1 in order. "
    "1) For each image index, check if it shows actual food, produce, dairy, grains, spices, or cooking ingredients "
    "and is readable. If an image is non-food (e.g., selfie, receipt, empty wall, pet) or too blurry to read, "
    "add it to rejected_images with a short reason ('not_food' or 'unreadable_blur'). "
    "2) From all valid food images combined, extract a clean, deduplicated list of singular food ingredient names "
    "in Title Case into food_items. Ignore plates, countertops, packaging text, and hands."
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


class RejectedImageNote(BaseModel):
    image_index: int = Field(description="0-based index of the rejected image in the input list.")
    reason: str = Field(description="Short reason: 'not_food' or 'unreadable_blur'.")


class ExtractionResult(BaseModel):
    rejected_images: List[RejectedImageNote] = Field(
        default_factory=list,
        description="Any input image that does not contain food or is too blurry to identify ingredients.",
    )
    food_items: List[str] = Field(
        default_factory=list,
        description="Deduplicated, singular Title Case list of visible food ingredients across valid images.",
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
# Storage & Local Image Quality Validation
# ---------------------------------------------------------------------------
def _mime_from_uri(uri: str) -> str:
    ext = uri.rsplit(".", 1)[-1].lower() if "." in uri else "jpg"
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")


def _download_gcs_bytes(uri: str) -> bytes:
    if not isinstance(uri, str) or not uri.startswith(f"gs://{BUCKET_NAME}/"):
        raise ValueError(f"Invalid or unauthorized GCS URI: {uri}")
    without_scheme = uri[5:]
    bucket_name, blob_name = without_scheme.split("/", 1)
    return storage_client.bucket(bucket_name).blob(blob_name).download_as_bytes()


def _validate_image_bytes(raw_bytes: bytes) -> tuple[bool, str]:
    """Fast local check for corrupt, tiny, blank/solid, dark/overexposed, and blurry images."""
    if not raw_bytes or len(raw_bytes) < 1024:
        return False, "empty_or_corrupt"

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.width < 200 or img.height < 200:
                return False, f"resolution_too_low ({img.width}x{img.height})"
            img.thumbnail((512, 512))
            gray = img.convert("L")
    except Exception:
        return False, "corrupt_or_unsupported_image"

    arr = np.asarray(gray, dtype=np.float32)
    mean_val = float(arr.mean())
    std_val = float(arr.std())

    if std_val < 12.0:
        return False, "blank_or_solid_image"
    if mean_val < 25.0:
        return False, "too_dark"
    if mean_val > 240.0:
        return False, "overexposed"

    # 3x3 Laplacian variance for blur detection
    edges = gray.filter(ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128))
    lap_var = float((np.asarray(edges, dtype=np.float32) - 128.0).var())
    if lap_var < BLUR_THRESHOLD:
        return False, f"blurry (score={lap_var:.1f} < {BLUR_THRESHOLD})"

    return True, "ok"


# ---------------------------------------------------------------------------
# HTTP entry point
# ---------------------------------------------------------------------------
@functions_framework.http
def check_and_extract_images(request):
    headers = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
        "Content-Type": "application/json",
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
        log_event("api2_request", "error", severity="WARNING", variant=VARIANT, validation=VALIDATION_MODE,
                  request_id=rid, error_code="INVALID_REQUEST", latency_ms=_ms(t0),
                  image_count=0, reason="image_uri missing or not a list")
        return (
            json.dumps({"request_id": request_id, "status": "error", "error": "Missing image_uri list"}),
            400,
            headers,
        )

    try:
        # Step 1: Download from GCS & run local quality validation
        t_dl = time.perf_counter()
        downloaded = []
        rejected_images = {}

        for uri in image_uris:
            try:
                raw_bytes = _download_gcs_bytes(uri)
                downloaded.append((uri, raw_bytes))
            except Exception as dl_exc:
                rejected_images[str(uri)] = f"download_failed: {dl_exc}"
        gcs_download_ms = _ms(t_dl)

        t_val = time.perf_counter()
        valid_uris = []
        parts = []
        for uri, raw_bytes in downloaded:
            is_ok, reason = _validate_image_bytes(raw_bytes)
            if not is_ok:
                rejected_images[uri] = reason
                continue
            valid_uris.append(uri)
            parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=_mime_from_uri(uri)))
        validation_ms = _ms(t_val)

        log_event("api2_validation", "ok" if valid_uris else "error",
                  severity="INFO" if valid_uris else "WARNING",
                  variant=VARIANT, validation=VALIDATION_MODE, request_id=rid,
                  latency_ms=validation_ms, valid_count=len(valid_uris),
                  rejected_count=len(rejected_images))

        # Short-circuit before calling Gemini if every image failed local checks
        if not valid_uris:
            latency_ms = _ms(t0)
            log_event("api2_request", "error", severity="WARNING", variant=VARIANT,
                      validation=VALIDATION_MODE, request_id=rid, error_code="ALL_IMAGES_REJECTED",
                      latency_ms=latency_ms, image_count=image_count,
                      gcs_download_ms=gcs_download_ms, validation_ms=validation_ms)
            return (
                json.dumps({
                    "request_id": request_id,
                    "status": "rejected",
                    "latency_ms": latency_ms,
                    "sub_timings": {
                        "gcs_download_ms": gcs_download_ms,
                        "validation_ms": validation_ms,
                        "gemini_ms": 0,
                    },
                    "results": {
                        "food_items": [],
                        "used_images": [],
                        "rejected_images": rejected_images,
                    },
                }),
                400,
                headers,
            )

        parts.append(PROMPT)

        # Step 2: Single Gemini call for all locally valid images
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
            log_event("api2_gemini_call", "error", variant=VARIANT, validation=VALIDATION_MODE,
                      request_id=rid, model=GEMINI_MODEL, image_count=len(valid_uris),
                      gcs_download_ms=gcs_download_ms, validation_ms=validation_ms,
                      latency_ms=_ms(t_ai), error_code=_error_code(exc),
                      error_type=type(exc).__name__, error_message=str(exc))
            raise
        gemini_ms = _ms(t_ai)

        usage = response.usage_metadata
        tokens_in = (getattr(usage, "prompt_token_count", None) or 0) if usage else 0
        tokens_out = (getattr(usage, "candidates_token_count", None) or 0) if usage else 0
        tokens_total = (getattr(usage, "total_token_count", None) or (tokens_in + tokens_out)) if usage else 0

        # Step 3: Merge semantic rejections & clean the ingredient list
        parsed = json.loads(response.text or "{}")
        ai_rejected_indices = set()
        for note in parsed.get("rejected_images", []):
            idx = note.get("image_index")
            if isinstance(idx, int) and 0 <= idx < len(valid_uris):
                ai_rejected_indices.add(idx)
                rejected_images[valid_uris[idx]] = note.get("reason", "not_food_or_unreadable")

        used_images = [uri for i, uri in enumerate(valid_uris) if i not in ai_rejected_indices]
        items = sorted({item.strip().title() for item in parsed.get("food_items", []) if item.strip()})
        latency_ms = _ms(t0)

        if not items:
            log_event("api2_request", "error", severity="WARNING", variant=VARIANT,
                      validation=VALIDATION_MODE, request_id=rid, error_code="NO_FOOD_ITEMS_FOUND",
                      latency_ms=latency_ms, image_count=image_count,
                      gcs_download_ms=gcs_download_ms, validation_ms=validation_ms,
                      gemini_ms=gemini_ms, tokens_total=tokens_total)
            return (
                json.dumps({
                    "request_id": request_id,
                    "status": "rejected",
                    "latency_ms": latency_ms,
                    "sub_timings": {
                        "gcs_download_ms": gcs_download_ms,
                        "validation_ms": validation_ms,
                        "gemini_ms": gemini_ms,
                    },
                    "results": {
                        "food_items": [],
                        "used_images": used_images,
                        "rejected_images": rejected_images,
                    },
                }),
                400,
                headers,
            )

        log_event("api2_gemini_call", "ok", variant=VARIANT, validation=VALIDATION_MODE,
                  request_id=rid, model=GEMINI_MODEL, image_count=len(valid_uris),
                  gcs_download_ms=gcs_download_ms, validation_ms=validation_ms,
                  latency_ms=gemini_ms, ingredient_count=len(items),
                  tokens_in=tokens_in, tokens_out=tokens_out, tokens_total=tokens_total)
        log_event("api2_request", "ok", variant=VARIANT, validation=VALIDATION_MODE,
                  request_id=rid, latency_ms=latency_ms, image_count=image_count,
                  gcs_download_ms=gcs_download_ms, validation_ms=validation_ms,
                  gemini_ms=gemini_ms, food_item_count=len(items), tokens_total=tokens_total)

        return (
            json.dumps({
                "request_id": request_id,
                "status": "success",
                "latency_ms": latency_ms,
                "sub_timings": {
                    "gcs_download_ms": gcs_download_ms,
                    "validation_ms": validation_ms,
                    "gemini_ms": gemini_ms,
                },
                "results": {
                    "food_items": items,
                    "used_images": used_images,
                    "rejected_images": rejected_images,
                },
            }),
            200,
            headers,
        )

    except Exception as exc:
        code = _error_code(exc)
        log_event("api2_request", "error", severity="ERROR", variant=VARIANT, validation=VALIDATION_MODE,
                  request_id=rid, error_code=code, latency_ms=_ms(t0),
                  image_count=image_count, error_type=type(exc).__name__,
                  error_message=str(exc))
        return (
            json.dumps({"request_id": request_id, "status": "error", "error": str(exc)}),
            500,
            headers,
        )
