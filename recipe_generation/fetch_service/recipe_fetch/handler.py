"""
itc-recipe-fetch - the service the frontend calls.

First request:
    {"request_id": "abc123", "items": ["Mutton", "Onions", ...]}
"Generate more" (round 2, 3, 4):
    {"request_id": "abc123", "items": [...], "round": 2,
     "next_source": "datastore" | "llm",           <- copied from the previous response
     "shown_recipe_ids": ["1219558788", ...],      <- datastore recipes already shown
     "shown_titles": ["Salli Boti", "Spicy Mutton Curry", ...]}   <- every title already shown

Routing:
    next_source "datastore"  -> search the datastore, skip recipes already shown,
                                return the next matches now; the LLM fills any gap
    next_source "llm"        -> the datastore already ran out: no search,
                                reply at once and let the LLM make all 5

The response carries "next_source" for the NEXT click:
    "llm" if this batch needed the LLM (datastore exhausted), else "datastore".
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from shared import config, logger, matcher, responses, cloud_tasks
from recipe_fetch import search

# request_id is used in Firestore document IDs and Cloud Task names.
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
SOURCES = ("datastore", "llm")

# Create the Vertex AI Search client as soon as the service starts (not on the first request).
threading.Thread(target=search.warm_up, daemon=True).start()

# Used when ENQUEUE_IN_BACKGROUND=true: the Cloud Task is created after the frontend has its answer.
_enqueue_pool = ThreadPoolExecutor(max_workers=8)


def handle(request):
    received_at = time.time()
    start = time.perf_counter()
    if request.method != "POST":
        return {"status": "error", "error": {"code": "METHOD_NOT_ALLOWED", "message": "Use POST."}}, 405
    if config.API_KEY and request.headers.get("X-API-Key") != config.API_KEY:
        logger.warning(None, "auth", "Rejected: invalid API key")
        return {"status": "error", "error": {"code": "UNAUTHORIZED", "message": "Invalid API key."}}, 401

    # 1. Read and validate the request
    body = request.get_json(silent=True) or {}
    request_id = body.get("request_id")
    problem = validate(body)
    validate_ms = (time.perf_counter() - start) * 1000
    if problem:
        logger.warning(request_id, "validate", "Rejected: invalid request", reason=problem)
        return responses.invalid_request(request_id, problem), 400

    items = [item.strip() for item in body["items"]]
    round_no = body.get("round") or 1
    source = (body.get("next_source") or "datastore") if round_no > 1 else "datastore"
    shown_ids = {str(i) for i in body.get("shown_recipe_ids") or []}
    shown_titles = [str(t) for t in body.get("shown_titles") or []]
    count = config.DEFAULT_RECIPE_COUNT
    # one id per batch (abc123, abc123-r2, ...): used for logs, the Cloud Task and Firestore
    batch_id = request_id if round_no == 1 else f"{request_id}-r{round_no}"
    logger.info(batch_id, "request", "Request received", items=len(items), round=round_no,
                source=source, shown=len(shown_ids) + len(shown_titles))
    logger.timing(batch_id, "fetch_validate", validate_ms)

    # 2. Datastore (skipped when an earlier batch already showed it has run out)
    page = []
    if source == "datastore":
        try:
            with logger.timed(batch_id, "datastore_search"):
                candidates = search.search_recipes(responses.question(items), config.SEARCH_CANDIDATES)
        except Exception:
            logger.error(batch_id, "datastore_search", "Search failed; continuing with no datastore recipes",
                         exc=True)
            candidates = []
        with logger.timed(batch_id, "datastore_match"):
            ranked = [r for r in matcher.ranked_matches(candidates, items)
                      if responses.recipe_id(r) not in shown_ids]      # never repeat a shown recipe
        page = ranked[:count]
        logger.info(batch_id, "match", "Datastore recipes matched", candidates=len(candidates),
                    new_matches=len(ranked), this_batch=len(page))
    else:
        logger.info(batch_id, "match", "Datastore skipped: it ran out in an earlier batch")

    # 3. Anything missing goes to the LLM (generate service, via Cloud Tasks)
    missing = count - len(page)
    next_source = "llm" if missing > 0 else "datastore"
    datastore_response = responses.datastore_response(request_id, items, page, count, round_no, next_source)

    if missing > 0:
        page_titles = [r["recipeTitle"] for r in datastore_response["results"]]
        job = {
            "document_id": batch_id,
            "request_id": request_id,
            "round": round_no,
            "items": items,
            "missing": missing,
            "requested_count": count,
            "existing_count": len(page),
            # every title the user has seen or is about to see: never generate these again
            "exclude_titles": list(dict.fromkeys(shown_titles + page_titles)),
            # for timing: when the frontend request arrived / when the task was created
            "fetch_received_at": received_at,
            "enqueued_at": time.time(),
        }
        if config.ENQUEUE_IN_BACKGROUND:
            _enqueue_pool.submit(_enqueue, batch_id, job, config.ENQUEUE_ATTEMPTS)   # answer first
        else:
            _enqueue(batch_id, job, 1)

    logger.timing(batch_id, "fetch_total", (time.perf_counter() - start) * 1000,
                  status=datastore_response["Status"], round=round_no, next_source=next_source,
                  returned=len(page), missing=missing, items=len(items))
    return datastore_response, 200


def _enqueue(batch_id, job, attempts):
    """Create the Cloud Task. Safe to repeat: the task is named after the batch, so a second
    create is answered 'already exists'. In background mode nobody is waiting for the result,
    so a failure is retried a few times and then logged."""
    for attempt in range(1, attempts + 1):
        try:
            with logger.timed(batch_id, "enqueue_task", attempt=attempt,
                              background=config.ENQUEUE_IN_BACKGROUND):
                cloud_tasks.enqueue_generation(job)
            return
        except Exception:
            if attempt == attempts:
                logger.error(batch_id, "enqueue", "Could not create Cloud Task", exc=True)
            else:
                logger.warning(batch_id, "enqueue", "Cloud Task creation failed; trying again",
                               attempt=attempt, exc=True)
                time.sleep(0.2 * attempt)


def validate(body):
    """Return an error message, or None if the request is fine."""
    request_id = body.get("request_id")
    if not isinstance(request_id, str) or not REQUEST_ID_PATTERN.match(request_id):
        return "The request_id field is required and may contain only letters, numbers, - and _."

    items = body.get("items")
    if (not isinstance(items, list) or not items
            or not all(isinstance(i, str) and i.strip() for i in items)):
        return "The items field is required and must contain a list of ingredients."

    round_no = body.get("round", 1)
    max_round = 1 + config.MAX_GENERATE_MORE_ROUNDS
    if not isinstance(round_no, int) or isinstance(round_no, bool) or not 1 <= round_no <= max_round:
        return (f"The round field must be a whole number from 1 to {max_round} "
                f"(\"Generate more\" is allowed {config.MAX_GENERATE_MORE_ROUNDS} times).")

    if round_no > 1:
        if body.get("next_source", "datastore") not in SOURCES:
            return "The next_source field must be \"datastore\" or \"llm\" (copy it from the previous response)."
        for field in ("shown_recipe_ids", "shown_titles"):
            value = body.get(field, [])
            if not isinstance(value, list) or not all(isinstance(v, (str, int)) for v in value):
                return f"The {field} field must be a list."
    return None