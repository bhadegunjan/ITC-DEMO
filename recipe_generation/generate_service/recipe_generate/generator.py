"""
Gemini calls: generate the missing recipes, then keep only those that pass the guardrails.

GENERATION_MODE:
  parallel (default, fastest) - one call per recipe, each in a different style, all at the
                                same time, plus spares. As soon as enough recipes pass the
                                guardrails we stop waiting; slow calls are abandoned.
  single                      - one call writes all recipes
Every call has a time limit (GEMINI_CALL_TIMEOUT_SECONDS), and the whole generation has a
deadline (GENERATION_DEADLINE_SECONDS), so one slow Gemini answer cannot hold up the batch.
"""
import json
import random
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from google import genai
from google.genai import types

from shared import config, logger, matcher
from recipe_generate.guardrails import (
    SAFETY_SETTINGS, SafetyBlocked, blocked_reason, clean_items, exclude_parts, keep_valid,
    required_count,
)
from recipe_generate.prompts import (
    ONE_RECIPE_PROMPT, PROMPT, RECIPE_OBJECT_SCHEMA, RECIPE_SCHEMA, STYLE_SLOTS,
    SYSTEM_INSTRUCTION,
)

_client = None

# ---------------------------------------------------------------------------
# Gemini calls (system instruction + safety settings)
# ---------------------------------------------------------------------------

def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(
            vertexai=True, project=config.PROJECT_ID, location=config.GEMINI_LOCATION
        )
    return _client


def warm_up():
    _get_client()


_thinking_level = None      # set on first call; falls back to LOW if the model rejects MINIMAL


def _thinking_config():
    """Gemini 2.x models take a thinking budget in tokens (0 = no thinking, fastest);
    Gemini 3.x models take a thinking level (minimal / low / ...)."""
    if config.GEMINI_MODEL.startswith("gemini-2"):
        return types.ThinkingConfig(thinking_budget=config.GEMINI_THINKING_BUDGET)
    return types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, _thinking_level))


def reset_client():
    """Forget the Gemini client (used when the model or location setting changes)."""
    global _client, _thinking_level
    _client, _thinking_level = None, None


def _generate(prompt, schema, timeout_seconds):
    global _thinking_level
    if _thinking_level is None:
        _thinking_level = config.GEMINI_THINKING_LEVEL.upper()
    try:
        return _get_client().models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                safety_settings=SAFETY_SETTINGS,
                thinking_config=_thinking_config(),
                response_mime_type="application/json",
                response_schema=schema,
                max_output_tokens=config.GEMINI_MAX_OUTPUT_TOKENS * (5 if config.GENERATION_MODE == "single" else 1),
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
            ),
        )
    except Exception as error:
        if (not config.GEMINI_MODEL.startswith("gemini-2") and _thinking_level != "LOW"
                and "thinking" in str(error).lower()):
            _thinking_level = "LOW"          # model does not accept this level -> use LOW from now on
            return _generate(prompt, schema, timeout_seconds)
        raise


def _log_usage(request_id, step, response, **fields):
    """One line per Gemini call with its token counts (summed later in BigQuery).
    Logging only: never raises, so it cannot affect the call."""
    try:
        usage = getattr(response, "usage_metadata", None)
        tokens_in = getattr(usage, "prompt_token_count", None) or 0
        tokens_out = getattr(usage, "candidates_token_count", None) or 0
        tokens_thoughts = getattr(usage, "thoughts_token_count", None) or 0
        tokens_total = getattr(usage, "total_token_count", None) or (tokens_in + tokens_out + tokens_thoughts)
        logger.info(request_id, step, "Gemini usage", model=config.GEMINI_MODEL,
                    tokens_in=tokens_in, tokens_out=tokens_out,
                    tokens_thoughts=tokens_thoughts, tokens_total=tokens_total, **fields)
    except Exception:
        pass


def _call_gemini(request_id, step, prompt, schema, timeout_seconds=None, **timing_fields):
    """
    One guarded Gemini call: system instruction, safety settings, minimal thinking (faster),
    a time limit, JSON output in `schema`. Returns the parsed JSON (None if unusable).
    Raises SafetyBlocked if Gemini's safety filters block it.
    """
    with logger.timed(request_id, step, **timing_fields):
        response = _generate(prompt, schema, timeout_seconds or config.GEMINI_CALL_TIMEOUT_SECONDS)
    _log_usage(request_id, step, response, **timing_fields)
    reason = blocked_reason(response)
    if reason:
        raise SafetyBlocked(reason)
    try:
        return json.loads(response.text or "null")
    except json.JSONDecodeError:
        logger.warning(request_id, step, "Gemini returned invalid JSON")
        return None


def _ask_gemini(request_id, items, count, exclude_titles):
    """SINGLE mode: one Gemini call writes all `count` recipes."""
    prompt = PROMPT.format(count=count, items=", ".join(items), exclude="; ".join(exclude_titles) or "none",
                           min_use=required_count(len(matcher.user_ingredients(items))))
    data = _call_gemini(request_id, "gemini_call", prompt, RECIPE_SCHEMA)
    return data if isinstance(data, list) else []


def _write_one(request_id, items, style, exclude_titles, other_styles=()):
    """PARALLEL mode: write ONE recipe in the given style."""
    prompt = ONE_RECIPE_PROMPT.format(items=", ".join(items), style=style,
                                      other_styles="; ".join(s for s in other_styles if s != style) or "none",
                                      exclude="; ".join(exclude_titles) or "none",
                                      min_use=required_count(len(matcher.user_ingredients(items))))
    recipe = _call_gemini(request_id, "gemini_recipe", prompt, RECIPE_OBJECT_SCHEMA, style=style)
    return recipe if isinstance(recipe, dict) else None


def _ask_gemini_parallel(request_id, items, count, exclude_titles, exclude):
    """
    PARALLEL mode:
      wave 1 - count + spares recipe calls AT THE SAME TIME, each a different style
               (styles are shuffled per request/round, so later rounds ask for other styles)
      wave 2 - if still short when wave 1 has answered OR after TOP_UP_AFTER_SECONDS
               (whichever comes first), and there is time left: a few more calls in new
               styles, told to avoid the dishes already kept. Slow wave-1 calls keep running
               and are used if they finish first.
    Each call is told which styles the other calls are writing, so dishes stay different.
    Stops as soon as `count` recipes pass the guardrails, or at the deadline; slower calls
    are abandoned. Returns every recipe that arrived (generate_recipes keeps the valid ones).
    """
    styles = list(STYLE_SLOTS)
    random.Random(request_id).shuffle(styles)            # different styles for each round
    deadline = time.monotonic() + config.GENERATION_DEADLINE_SECONDS
    pool = ThreadPoolExecutor(max_workers=len(styles))
    recipes, enough, waves, started = [], False, 0, 0

    def launch(n, avoid):
        nonlocal started
        batch = styles[started:started + n]
        started += len(batch)
        return {pool.submit(_write_one, request_id, items, style, avoid, batch) for style in batch}

    started_at = time.monotonic()
    pending = launch(count + config.SPARE_RECIPES, exclude_titles)
    waves = 1
    with logger.timed(request_id, "gemini_recipes_parallel"):
        while not enough:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                break
            # wave 2 (top-up): still short and either every call has answered, or
            # TOP_UP_AFTER_SECONDS have passed (do not wait for a few slow calls)
            hedge_due = now - started_at >= config.TOP_UP_AFTER_SECONDS
            if waves < 2 and (not pending or hedge_due):
                valid = keep_valid(request_id, recipes, items, exclude, quiet=True)
                missing = count - len(valid)
                if started < len(styles) and remaining >= config.TOP_UP_MIN_SECONDS:
                    avoid = list(exclude_titles) + [r.get("title", "") for r in valid]
                    pending |= launch(missing + 1, avoid)
                    waves += 1
                    logger.info(request_id, "gemini_recipes_parallel", "Top-up wave started",
                                missing=missing, calls=missing + 1, still_running=len(pending) - missing - 1)
                    continue
                if not pending:
                    break
            if not pending:
                break
            wake = remaining if waves >= 2 or hedge_due else min(
                remaining, config.TOP_UP_AFTER_SECONDS - (now - started_at))
            done, pending = wait(pending, timeout=max(wake, 0.05), return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    recipe = future.result()
                    if recipe:
                        recipes.append(recipe)
                except SafetyBlocked as blocked:
                    logger.warning(request_id, "gemini_recipe", "One recipe blocked by safety filters",
                                   reason=str(blocked))
                except Exception as error:
                    logger.warning(request_id, "gemini_recipe", "One recipe call failed",
                                   error=f"{type(error).__name__}: {str(error)[:300]}")
            # stop waiting as soon as enough recipes pass every check
            enough = len(keep_valid(request_id, recipes, items, exclude, quiet=True)) >= count
    pool.shutdown(wait=False, cancel_futures=True)      # do not wait for the slow ones
    logger.info(request_id, "gemini_recipes_parallel", "Parallel calls finished", started=started,
                waves=waves, arrived=len(recipes), abandoned=len(pending), enough=enough)
    if not recipes:
        raise RuntimeError("No recipe call finished in time")
    return recipes


# ---------------------------------------------------------------------------
# Entry point used by handler.py
# ---------------------------------------------------------------------------

def generate_recipes(request_id, items, needed, exclude):
    """
    Generate `needed` recipes and return the ones that pass every check (can be fewer).
    `exclude` = everything already shown to the user (titles, optionally ingredients);
    none of it may come back under any name.

    GENERATION_MODE:
      parallel (default, faster) - one quick call plans distinct dishes, then one call
                                   per recipe, all at the same time
      single                      - one call writes all recipes
    Gemini errors are raised so Cloud Tasks can retry. A safety block returns no recipes.
    """
    safe_items = clean_items(request_id, items)
    if not safe_items:
        logger.error(request_id, "input_guard", "No usable ingredients after input checks")
        return []

    exclude_titles, _, _ = exclude_parts(exclude)
    try:
        if config.GENERATION_MODE == "parallel":
            raw = _ask_gemini_parallel(request_id, safe_items, needed, exclude_titles, exclude)
        else:
            raw = _ask_gemini(request_id, safe_items, needed, exclude_titles)
    except SafetyBlocked as blocked:
        logger.error(request_id, "gemini_call", "Blocked by Gemini safety filters", reason=str(blocked))
        return []

    with logger.timed(request_id, "guardrail_checks"):
        valid = keep_valid(request_id, raw, safe_items, exclude)[:needed]
    logger.info(request_id, "gemini_check", "Recipes checked",
                asked=needed, returned=len(raw), kept=len(valid))
    return valid