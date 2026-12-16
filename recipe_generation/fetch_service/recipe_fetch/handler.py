"""
itc-recipe-fetch - frontend-facing recipe retrieval service.

First request:
    {"request_id": "abc123", "items": ["Mutton", "Onions"]}

Generate-more request:
    {
      "request_id": "abc123",
      "items": ["Mutton", "Onions"],
      "round": 2,
      "next_source": "datastore" | "llm",
      "shown_recipe_ids": ["..."],
      "shown_titles": ["..."]
    }

The original request_id is used in every log across all rounds.
batch_id is a separate per-round identifier used for Cloud Tasks.
"""
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from shared import config, logger, matcher, responses, cloud_tasks
from recipe_fetch import search


REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
SOURCES = ("datastore", "llm")

# Warm up Vertex AI Search without delaying module import.
threading.Thread(target=search.warm_up, daemon=True).start()

# Used only when ENQUEUE_IN_BACKGROUND=true.
_enqueue_pool = ThreadPoolExecutor(max_workers=8)


def _json_error(request_id, code, message):
    return {
        "request_id": request_id or "unknown",
        "status": "error",
        "error": {
            "code": code,
            "message": message,
        },
    }


def _recipe_title(recipe):
    title = recipe.get("recipeTitle") or ""
    if isinstance(title, list):
        title = title[0] if title else ""
    return str(title).strip()


def handle(request):
    received_at = time.time()
    start = time.perf_counter()

    if request.method == "OPTIONS":
        return "", 204, {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, X-API-Key",
        }

    if request.method != "POST":
        return _json_error(
            None, "METHOD_NOT_ALLOWED", "Use POST."
        ), 405

    if config.API_KEY and request.headers.get("X-API-Key") != config.API_KEY:
        logger.warning(
            None,
            "auth",
            "Rejected request: invalid API key.",
            error_code="UNAUTHORIZED",
        )
        return _json_error(
            None, "UNAUTHORIZED", "Invalid API key."
        ), 401

    # --------------------------------------------------------
    # 1. Read and validate request
    # --------------------------------------------------------

    body = request.get_json(silent=True)

    if not isinstance(body, dict):
        logger.warning(
            None,
            "validate",
            "Rejected request: body is not a JSON object.",
            error_code="INVALID_REQUEST",
        )
        return _json_error(
            None,
            "INVALID_REQUEST",
            "Request body must be a valid JSON object.",
        ), 400

    raw_request_id = body.get("request_id")
    request_id = (
        raw_request_id.strip()
        if isinstance(raw_request_id, str)
        else None
    )

    problem = validate(body)

    validate_ms = (time.perf_counter() - start) * 1000

    if problem:
        logger.warning(
            request_id,
            "validate",
            "Rejected request: invalid request.",
            error_code="INVALID_REQUEST",
            reason=problem,
        )
        return responses.invalid_request(
            request_id or "unknown",
            problem,
        ), 400

    items = [item.strip() for item in body["items"]]
    round_no = body.get("round", 1)

    source = (
        body.get("next_source", "datastore")
        if round_no > 1
        else "datastore"
    )

    shown_ids = {
        str(value)
        for value in body.get("shown_recipe_ids", [])
    }

    shown_titles = [
        str(value).strip()
        for value in body.get("shown_titles", [])
    ]

    shown_title_keys = {
        title.casefold()
        for title in shown_titles
        if title
    }

    count = config.DEFAULT_RECIPE_COUNT

    # Per-round identifier for task naming; do not use it as request_id.
    batch_id = (
        request_id
        if round_no == 1
        else f"{request_id}-r{round_no}"
    )

    logger.info(
        request_id,
        "request",
        "Recipe fetch request received.",
        batch_id=batch_id,
        item_count=len(items),
        round=round_no,
        source=source,
        shown_id_count=len(shown_ids),
        shown_title_count=len(shown_title_keys),
    )

    logger.timing(
        request_id,
        "fetch_validate",
        validate_ms,
        batch_id=batch_id,
        round=round_no,
    )

    # --------------------------------------------------------
    # 2. Search datastore unless a previous round exhausted it
    # --------------------------------------------------------

    page = []
    candidates = []

    if source == "datastore":
        try:
            with logger.timed(
                request_id,
                "datastore_search",
                batch_id=batch_id,
            ):
                candidates = search.search_recipes(
                    responses.question(items),
                    config.SEARCH_CANDIDATES,
                )

        except Exception as exc:
            # A search failure is NOT the same as an empty datastore.
            # Do not enqueue generation or set next_source="llm" here:
            # the frontend should be able to retry the same fetch request.
            logger.error(
                request_id,
                "datastore_search",
                "Vertex AI Search failed; request cannot determine datastore availability.",
                exc=True,
                error_code="DATASTORE_SEARCH_FAILED",
                error_type=type(exc).__name__,
                batch_id=batch_id,
            )
            return _json_error(
                request_id,
                "DATASTORE_SEARCH_FAILED",
                "Unable to search existing recipes. Please retry.",
            ), 503

        try:
            with logger.timed(
                request_id,
                "datastore_match",
                batch_id=batch_id,
            ):
                ranked = matcher.ranked_matches(candidates, items)

                # Exclude both IDs and titles already shown to avoid repeats
                # when datastore documents have duplicate or missing IDs.
                filtered = []
                seen_page_ids = set()
                seen_page_titles = set()

                for recipe in ranked:
                    recipe_id = responses.recipe_id(recipe)
                    title_key = _recipe_title(recipe).casefold()

                    if recipe_id and recipe_id in shown_ids:
                        continue

                    if title_key and title_key in shown_title_keys:
                        continue

                    if recipe_id and recipe_id in seen_page_ids:
                        continue

                    if title_key and title_key in seen_page_titles:
                        continue

                    if recipe_id:
                        seen_page_ids.add(recipe_id)

                    if title_key:
                        seen_page_titles.add(title_key)

                    filtered.append(recipe)

                ranked = filtered

        except Exception as exc:
            logger.error(
                request_id,
                "datastore_match",
                "Failed while matching datastore recipes.",
                exc=True,
                error_code="RECIPE_MATCH_FAILED",
                error_type=type(exc).__name__,
                batch_id=batch_id,
            )
            return _json_error(
                request_id,
                "RECIPE_MATCH_FAILED",
                "Unable to process existing recipe matches.",
            ), 500

        page = ranked[:count]

        logger.info(
            request_id,
            "match",
            "Datastore recipes matched.",
            batch_id=batch_id,
            candidate_count=len(candidates),
            new_match_count=len(ranked),
            returned_count=len(page),
        )

    else:
        logger.info(
            request_id,
            "match",
            "Datastore skipped because a previous round selected the LLM source.",
            batch_id=batch_id,
        )

    # --------------------------------------------------------
    # 3. Determine how many recipes need generation
    # --------------------------------------------------------

    missing = count - len(page)

    next_source = (
        "llm"
        if missing > 0
        else "datastore"
    )

    datastore_response = responses.datastore_response(
        request_id,
        items,
        page,
        count,
        round_no,
        next_source,
    )

    # --------------------------------------------------------
    # 4. Enqueue AI generation if datastore has a shortfall
    # --------------------------------------------------------

    if missing > 0:

        page_titles = [
            result["recipeTitle"]
            for result in datastore_response["results"]
            if result.get("recipeTitle")
        ]

        job = {
            "document_id": batch_id,
            "request_id": request_id,
            "round": round_no,
            "items": items,
            "missing": missing,
            "requested_count": count,
            "existing_count": len(page),

            # Exclude every title previously shown and every title
            # in the current datastore response.
            "exclude_titles": list(dict.fromkeys(
                shown_titles + page_titles
            )),

            "fetch_received_at": received_at,
            "enqueued_at": time.time(),
        }

        if config.ENQUEUE_IN_BACKGROUND:
            try:
                _enqueue_pool.submit(
                    _enqueue,
                    request_id,
                    batch_id,
                    job,
                    config.ENQUEUE_ATTEMPTS,
                )
                logger.info(
                    request_id,
                    "enqueue",
                    "Background Cloud Task creation scheduled.",
                    batch_id=batch_id,
                    missing=missing,
                )
            except Exception as exc:
                logger.error(
                    request_id,
                    "enqueue",
                    "Could not schedule background Cloud Task creation.",
                    exc=True,
                    error_code="TASK_ENQUEUE_SCHEDULE_FAILED",
                    error_type=type(exc).__name__,
                    batch_id=batch_id,
                )
        else:
            _enqueue(
                request_id,
                batch_id,
                job,
                1,
            )

    # --------------------------------------------------------
    # 5. Request completion
    # --------------------------------------------------------

    logger.timing(
        request_id,
        "fetch_total",
        (time.perf_counter() - start) * 1000,
        batch_id=batch_id,
        status=(
            "ok"
            if datastore_response["Status"] == "complete"
            else "partial"
        ),
        round=round_no,
        next_source=next_source,
        returned_count=len(page),
        missing_count=missing,
        item_count=len(items),
    )

    return datastore_response, 200


def _enqueue(request_id, batch_id, job, attempts):
    """
    Create the Cloud Task. The Cloud Task name is batch_id so each round
    is independently idempotent. Logs always retain the original request_id.
    """

    for attempt in range(1, attempts + 1):
        try:
            with logger.timed(
                request_id,
                "enqueue_task",
                batch_id=batch_id,
                attempt=attempt,
                background=config.ENQUEUE_IN_BACKGROUND,
            ):
                cloud_tasks.enqueue_generation(job)

            return True

        except Exception as exc:
            if attempt == attempts:
                logger.error(
                    request_id,
                    "enqueue",
                    "Could not create Cloud Task after retries.",
                    exc=True,
                    error_code="TASK_ENQUEUE_FAILED",
                    error_type=type(exc).__name__,
                    batch_id=batch_id,
                    attempt=attempt,
                )
            else:
                logger.warning(
                    request_id,
                    "enqueue",
                    "Cloud Task creation failed; retrying.",
                    exc=True,
                    error_code="TASK_ENQUEUE_RETRY",
                    batch_id=batch_id,
                    attempt=attempt,
                )
                time.sleep(0.2 * attempt)

    return False


def validate(body):
    """Return an error message, or None if the request is valid."""

    request_id = body.get("request_id")

    if (
        not isinstance(request_id, str)
        or not REQUEST_ID_PATTERN.fullmatch(request_id.strip())
    ):
        return (
            "The request_id field is required and may contain "
            "only letters, numbers, - and _."
        )

    items = body.get("items")

    if (
        not isinstance(items, list)
        or not items
        or not all(
            isinstance(item, str) and item.strip()
            for item in items
        )
    ):
        return (
            "The items field is required and must contain "
            "a list of non-empty ingredient names."
        )

    round_no = body.get("round", 1)

    max_round = 1 + config.MAX_GENERATE_MORE_ROUNDS

    if (
        not isinstance(round_no, int)
        or isinstance(round_no, bool)
        or not 1 <= round_no <= max_round
    ):
        return (
            f"The round field must be a whole number from 1 to {max_round} "
            f"(Generate more is allowed {config.MAX_GENERATE_MORE_ROUNDS} times)."
        )

    if round_no > 1:

        if body.get("next_source", "datastore") not in SOURCES:
            return (
                'The next_source field must be "datastore" or "llm" '
                "(copy it from the previous response)."
            )

        for field_name in ("shown_recipe_ids", "shown_titles"):

            value = body.get(field_name, [])

            if (
                not isinstance(value, list)
                or not all(
                    isinstance(v, (str, int)) and not isinstance(v, bool)
                    for v in value
                )
            ):
                return f"The {field_name} field must be a list of strings or IDs."

    return None
