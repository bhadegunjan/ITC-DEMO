"""
itc-recipe-generate - called only by Cloud Tasks (job created by itc-recipe-fetch).

1. verify the Cloud Tasks token
2. check whether this batch has already been saved
3. make one Gemini generation call for all missing recipes
4. validate the returned recipes once; do not generate top-ups or spare recipes
5. save the response in Firestore, then send it to the webhook service

Cloud Run concurrency/scaling handles separate incoming task requests. This handler does
not create an application thread pool or parallel Gemini calls within one task.
"""
import threading
import time

from shared import config, logger, responses, cloud_tasks
from recipe_generate import generator, store, webhook



def _warm_up():
    """Create the Firestore and Gemini clients as soon as the service starts."""
    for component, create in (("firestore", store.warm_up), ("gemini", generator.warm_up)):
        try:
            create()
            logger.info(None, "startup_warmup", "Client warm-up completed", component=component)
        except Exception:
            # Warm-up is best-effort; the request path will retry client creation.
            logger.warning(None, "startup_warmup", "Client warm-up failed",
                           component=component, exc=True)


threading.Thread(target=_warm_up, daemon=True).start()


def handle(request):
    start = time.perf_counter()
    if request.method != "POST":
        logger.warning(None, "request_validation", "Rejected request with unsupported method",
                       method=request.method, status="error")
        return {"status": "error", "error": {"code": "METHOD_NOT_ALLOWED", "message": "Use POST."}}, 405
    if not cloud_tasks.is_from_cloud_tasks(request):
        logger.warning(None, "auth", "Rejected: call without a valid Cloud Tasks token")
        return {"status": "error", "error": {"code": "FORBIDDEN", "message": "Not allowed."}}, 403

    job = request.get_json(silent=True)
    if not isinstance(job, dict):
        logger.warning(None, "request_validation", "Rejected invalid Cloud Task payload",
                       reason="body_not_json_object", status="error")
        return {"status": "error", "error": {"code": "INVALID_TASK_PAYLOAD",
                "message": "The task body must be a JSON object."}}, 200

    request_id = job.get("request_id") or job.get("document_id")
    if not isinstance(request_id, str) or not request_id.strip():
        logger.warning(None, "request_validation", "Rejected task without request_id",
                       status="error")
        return {"status": "error", "error": {"code": "MISSING_REQUEST_ID",
                "message": "request_id is required."}}, 200
    request_id = request_id.strip()

    document_id = job.get("document_id") or request_id
    if not isinstance(document_id, str) or not document_id.strip():
        logger.warning(request_id, "request_validation", "Rejected invalid document_id",
                       status="error")
        return {"status": "error", "error": {"code": "INVALID_DOCUMENT_ID",
                "message": "document_id must be a non-empty string."}}, 200
    document_id = document_id.strip()

    items = job.get("items")
    if not isinstance(items, list) or not items or not all(isinstance(item, str) for item in items):
        logger.warning(request_id, "request_validation", "Rejected invalid ingredient list",
                       item_count=len(items) if isinstance(items, list) else None, status="error")
        return {"status": "error", "error": {"code": "INVALID_ITEMS",
                "message": "items must be a non-empty array of strings."}}, 200

    try:
        missing = int(job.get("missing", 0))
        requested_count = int(job.get("requested_count", missing + int(job.get("existing_count", 0))))
        existing_count = int(job.get("existing_count", 0))
        round_no = int(job.get("round", 1))
    except (TypeError, ValueError):
        logger.warning(request_id, "request_validation", "Rejected invalid recipe counts",
                       status="error")
        return {"status": "error", "error": {"code": "INVALID_COUNTS",
                "message": "missing, requested_count, existing_count and round must be integers."}}, 200

    if missing < 0 or requested_count < 0 or existing_count < 0 or round_no < 1:
        logger.warning(request_id, "request_validation", "Rejected out-of-range recipe counts",
                       missing=missing, requested_count=requested_count,
                       existing_count=existing_count, round=round_no, status="error")
        return {"status": "error", "error": {"code": "INVALID_COUNTS",
                "message": "Recipe counts cannot be negative and round must be at least 1."}}, 200

    exclude_titles = job.get("exclude_titles", [])
    if not isinstance(exclude_titles, list):
        logger.warning(request_id, "request_validation", "Rejected invalid exclude_titles",
                       status="error")
        return {"status": "error", "error": {"code": "INVALID_EXCLUDE_TITLES",
                "message": "exclude_titles must be an array."}}, 200

    attempt = cloud_tasks.retry_count(request) + 1
    logger.info(request_id, "task_received", "Cloud Task received", batch_id=document_id,
                requested_count=requested_count, existing_count=existing_count,
                missing_count=missing, round=round_no, attempt=attempt,
                ingredient_count=len(items), exclude_title_count=len(exclude_titles))
    enqueued_at = job.get("enqueued_at")
    if isinstance(enqueued_at, (int, float)):
        logger.timing(request_id, "queue_wait", (time.time() - enqueued_at) * 1000,
                      batch_id=document_id, attempt=attempt)

    # Read-before-generate avoids spending Gemini tokens on a task already completed.
    # Fail closed if Firestore cannot be checked: do not generate without the idempotency check.
    try:
        if _already_saved(document_id, request_id):
            logger.info(request_id, "duplicate_check", "Duplicate task skipped; batch already exists",
                        batch_id=document_id, duplicate=True, status="ok")
            return {"status": "skipped"}, 200
        logger.info(request_id, "duplicate_check", "No existing batch found; generation may proceed",
                    batch_id=document_id, duplicate=False)
    except Exception:
        logger.error(request_id, "store", "Could not check existing batch; generation not started",
                     batch_id=document_id, exc=True)
        if cloud_tasks.is_last_attempt(request):
            return {"status": "failed", "reason": "firestore pre-check failed"}, 200
        return {"status": "retry", "reason": "firestore pre-check failed"}, 500

    # Exactly one Gemini API call is made by generate_recipes for this execution.
    # If validation rejects some recipes, keep the valid subset; never top up or regenerate.
    try:
        with logger.timed(request_id, "generation_total", mode="single", batch_id=document_id):
            recipes = generator.generate_recipes(request_id, items, missing, exclude_titles)
    except Exception:
        if cloud_tasks.is_last_attempt(request):
            logger.error(request_id, "generate", "RECIPE_GENERATION_FAILED after last attempt",
                         batch_id=document_id, exc=True)
            return {"status": "failed"}, 200
        logger.warning(request_id, "generate", "Generation failed; Cloud Tasks will retry",
                       batch_id=document_id, exc=True)
        return {"status": "retry"}, 500

    # An empty batch is a failed generation: retry instead of delivering 0 recipes.
    if not recipes and missing > 0:
        if cloud_tasks.is_last_attempt(request):
            logger.error(request_id, "generate", "RECIPE_GENERATION_FAILED after last attempt: no usable recipes",
                         batch_id=document_id)
            return {"status": "failed", "error": {"code": "NO_USABLE_RECIPES",
                    "message": "Gemini did not return any usable recipes."}}, 200
        logger.warning(request_id, "generate", "No usable recipes from Gemini; Cloud Tasks will retry",
                       batch_id=document_id)
        return {"status": "retry", "error": {"code": "NO_USABLE_RECIPES",
                "message": "Gemini did not return any usable recipes. The task will be retried."}}, 500

    logger.info(request_id, "generation_result", "Gemini generation and validation finished",
                batch_id=document_id, requested_count=requested_count,
                existing_count=existing_count, generated_count=len(recipes),
                total_count=existing_count + len(recipes),
                response_status="completed" if existing_count + len(recipes) >= requested_count else "partial")

    payload = responses.ai_response(request_id, items, recipes, requested_count,
                                    existing_count, round_no)

    # Preserve the current Firestore contract: one generated_recipes document per batch.
    # Save first because the webhook delivery service updates webhook_status on that document.
    with logger.timed(request_id, "deliver_and_store", batch_id=document_id):
        stored = _save_with_retries(document_id, payload, request_id)
        if stored is None:
            logger.info(request_id, "store", "Skipped duplicate batch save; webhook not repeated",
                        batch_id=document_id)
            return {"status": "skipped", "reason": "batch already exists"}, 200
        if stored is False:
            if cloud_tasks.is_last_attempt(request):
                logger.error(request_id, "deliver_and_store", "RECIPE_DELIVERY_FAILED after last attempt",
                             batch_id=document_id)
                return {"status": "failed"}, 200
            return {"status": "retry", "reason": "firestore save failed; webhook not called"}, 500
        delivered = _send_to_webhook(document_id, document_id, payload, request_id)

    logger.info(request_id, "task_completed", "Generation task processing finished",
                batch_id=document_id, stored=bool(stored), webhook_delivered=delivered,
                requested_count=requested_count, existing_count=existing_count,
                generated_count=len(recipes), total_count=payload.get("total_count"),
                response_status=payload.get("Status"),
                status="ok" if delivered else "partial")

    logger.timing(request_id, "generate_total", (time.perf_counter() - start) * 1000,
                  batch_id=document_id, generated=len(recipes))
    if isinstance(job.get("fetch_received_at"), (int, float)):
        logger.timing(request_id, "end_to_end_total", (time.time() - job["fetch_received_at"]) * 1000,
                      batch_id=document_id, generated=len(recipes),
                      webhook_delivered=delivered, stored=stored)
    return {"status": "done", "generated_count": len(recipes),
            "webhook_delivered": delivered, "stored": stored,
            "response_status": payload.get("Status")}, 200


def _already_saved(document_id, request_id=None):
    """True if this batch already exists. Propagate read errors to avoid duplicate generation."""
    with logger.timed(request_id or document_id, "firestore_duplicate_check", batch_id=document_id):
        exists = store.recipes_exist(document_id)
    logger.info(request_id or document_id, "firestore_duplicate_check",
                "Existing batch lookup completed", batch_id=document_id, exists=exists)
    return exists


def _send_to_webhook(document_id, delivery_id, payload, request_id=None):
    """delivery_id = batch id (abc123 / abc123-r2); also the Firestore document id."""
    try:
        with logger.timed(request_id or document_id, "webhook_post", batch_id=document_id):
            status = webhook.send(payload, delivery_id)
        logger.info(request_id or document_id, "webhook_delivery", "Webhook accepted recipe response",
                    batch_id=document_id, http_status_code=status, attempt=1,
                    recipe_count=payload.get("generated_count", 0), delivered=True)
        return True
    except Exception:
        logger.error(request_id or document_id, "webhook_delivery",
                     "Webhook call failed; saved recipes remain available for recovery",
                     batch_id=document_id, attempt=1, delivered=False, exc=True)
        return False


def _save_with_retries(document_id, payload, request_id=None):
    for attempt in range(1, config.FIRESTORE_SAVE_ATTEMPTS + 1):
        try:
            with logger.timed(request_id or document_id, "firestore_save",
                               batch_id=document_id, attempt=attempt):
                created = store.save_generated(document_id, payload)
            logger.info(request_id or document_id, "firestore_save",
                        "AI recipe batch saved" if created else "Batch already exists; not overwritten",
                        batch_id=document_id, generated_count=payload["generated_count"],
                        total_count=payload.get("total_count"), round=payload.get("round"),
                        created=created)
            return True if created else None
        except Exception:
            logger.warning(request_id or document_id, "store", "Firestore save failed",
                           batch_id=document_id, attempt=attempt, exc=True)
            time.sleep(0.5 * attempt)
    logger.error(request_id or document_id, "store", "Firestore save failed after all attempts",
                 batch_id=document_id)
    return False