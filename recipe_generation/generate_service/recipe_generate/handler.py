"""
itc-recipe-generate - called only by Cloud Tasks (job created by itc-recipe-fetch).

1. verify the Cloud Tasks token
2. check if this batch is already saved (Cloud Tasks may deliver twice) - the check runs
   WHILE Gemini is working, and is used before anything is delivered
3. Gemini generates the missing recipes (guardrails + duplicate checks in generator.py)
4. store them in Firestore FIRST, then send them to the webhook service (which delivers them
   to the frontend). The webhook service writes webhook_status into the same Firestore document,
   so the document must exist before it is called (otherwise it answers 404).
5. errors:
     Gemini fails                      -> 500, Cloud Tasks retries
     Firestore fails                   -> 500, Cloud Tasks retries (webhook NOT called, so nothing was
                                          delivered and a retry cannot send the user a second batch)
     Firestore ok, webhook fails       -> 200, logged (Firestore is the backup for the webhook's retry)
   A retry after a successful save is skipped (the document already exists), so the
   webhook never receives the same batch twice.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from shared import config, logger, responses, cloud_tasks
from recipe_generate import generator, store, webhook

_pool = ThreadPoolExecutor(max_workers=16)     # service runs up to 20 requests at once


def _warm_up():
    """Create the Firestore and Gemini clients as soon as the service starts."""
    for create in (store.warm_up, generator.warm_up):
        try:
            create()
        except Exception:
            pass


threading.Thread(target=_warm_up, daemon=True).start()


def handle(request):
    start = time.perf_counter()
    if request.method != "POST":
        return {"status": "error", "error": {"code": "METHOD_NOT_ALLOWED", "message": "Use POST."}}, 405
    if not cloud_tasks.is_from_cloud_tasks(request):
        logger.warning(None, "auth", "Rejected: call without a valid Cloud Tasks token")
        return {"status": "error", "error": {"code": "FORBIDDEN", "message": "Not allowed."}}, 403

    job = request.get_json(silent=True) or {}
    document_id = job.get("document_id") or job.get("request_id", "")
    request_id = job.get("request_id", document_id)
    round_no = job.get("round", 1)
    items = job.get("items", [])
    attempt = cloud_tasks.retry_count(request) + 1
    logger.info(document_id, "generate", "Task received", missing=job.get("missing"), round=round_no,
                attempt=attempt)
    if job.get("enqueued_at"):
        # time between the fetch service creating the task and this service starting it
        logger.timing(document_id, "queue_wait", (time.time() - job["enqueued_at"]) * 1000, attempt=attempt)

    # 2. duplicate delivery check: started now, runs while Gemini works (saves its ~50 ms wait).
    #    Its answer is read after generation and BEFORE anything is delivered, so a duplicate
    #    task still never sends the user a second batch.
    if not document_id:
        logger.info(document_id, "generate", "Skipped: no document id")
        return {"status": "skipped"}, 200
    saved_check = _pool.submit(_already_saved, document_id)

    # 3. generate
    try:
        with logger.timed(document_id, "generation_total", mode=config.GENERATION_MODE):
            recipes = generator.generate_recipes(document_id, items, job.get("missing", 0),
                                                 job.get("exclude_titles", []))
        if not recipes:
            raise RuntimeError("Gemini returned no valid recipes")
    except Exception:
        if cloud_tasks.is_last_attempt(request):
            logger.error(document_id, "generate", "RECIPE_GENERATION_FAILED after last attempt", exc=True)
            return {"status": "failed"}, 200
        logger.warning(document_id, "generate", "Generation failed; Cloud Tasks will retry", exc=True)
        return {"status": "retry"}, 500

    if saved_check.result():
        logger.info(document_id, "generate", "Skipped: batch already saved (duplicate task delivery)")
        return {"status": "skipped"}, 200

    payload = responses.ai_response(request_id, items, recipes, job.get("requested_count", 0),
                                    job.get("existing_count", 0), round_no)

    # 4. store in Firestore first (the webhook service updates this document), then deliver
    with logger.timed(document_id, "deliver_and_store"):
        stored = _save_with_retries(document_id, payload)
        if not stored:
            # nothing was delivered yet, so a retry cannot send the user a second batch
            if cloud_tasks.is_last_attempt(request):
                logger.error(document_id, "deliver_and_store", "RECIPE_DELIVERY_FAILED after last attempt")
                return {"status": "failed"}, 200
            return {"status": "retry", "reason": "firestore save failed; webhook not called"}, 500
        delivered = _send_to_webhook(document_id, document_id, payload)   # 2nd = delivery_id
    logger.timing(document_id, "generate_total", (time.perf_counter() - start) * 1000,
                  generated=len(recipes))
    if job.get("fetch_received_at"):
        # whole flow: frontend request reached the fetch service -> AI recipes delivered/stored
        logger.timing(document_id, "end_to_end_total", (time.time() - job["fetch_received_at"]) * 1000,
                      generated=len(recipes), webhook_delivered=delivered, stored=stored)
    return {"status": "done", "generated_count": len(recipes),
            "webhook_delivered": delivered, "stored": stored}, 200


def _already_saved(document_id):
    """True if this batch is already in Firestore. If Firestore cannot be reached we answer False:
    the save itself never overwrites (create-only), so the worst case is one extra webhook POST."""
    try:
        with logger.timed(document_id, "firestore_check"):
            return store.recipes_exist(document_id)
    except Exception:
        logger.warning(document_id, "store", "Could not check for an existing batch; continuing", exc=True)
        return False


def _send_to_webhook(document_id, delivery_id, payload):
    """delivery_id = batch id (abc123 / abc123-r2); also the Firestore document id."""
    try:
        with logger.timed(document_id, "webhook_post"):
            status = webhook.send(payload, delivery_id)
        logger.info(document_id, "webhook", "Recipes sent to webhook", status_code=status)
        return True
    except Exception:
        logger.error(document_id, "webhook", "Webhook call failed; recipes are in Firestore for retry",
                     exc=True)
        return False


def _save_with_retries(document_id, payload):
    for attempt in range(1, config.FIRESTORE_SAVE_ATTEMPTS + 1):
        try:
            with logger.timed(document_id, "firestore_save", attempt=attempt):
                created = store.save_generated(document_id, payload)
            logger.info(document_id, "store", "AI recipes saved to Firestore" if created
                        else "Already saved; not overwritten", generated=payload["generated_count"],
                        round=payload.get("round"))
            return True
        except Exception:
            logger.warning(document_id, "store", "Firestore save failed", attempt=attempt, exc=True)
            time.sleep(0.5 * attempt)
    logger.error(document_id, "store", "Firestore save failed after all attempts")
    return False