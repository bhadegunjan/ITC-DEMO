"""Generate the missing recipes with exactly one Gemini generation call per task attempt.

The model is asked for `needed` recipes in one structured response. The backend validates
that response once and returns only the recipes that pass. It does not launch spare calls,
parallel per-recipe calls, or a top-up generation wave.
"""
import json

from google import genai
from google.genai import types

from shared import config, logger, matcher
from recipe_generate.guardrails import (
    SAFETY_SETTINGS,
    SafetyBlocked,
    blocked_reason,
    clean_items,
    exclude_parts,
    keep_valid,
    required_count,
    counted_ingredients,
)
from recipe_generate.prompts import PROMPT, RECIPE_SCHEMA, SYSTEM_INSTRUCTION

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(
            vertexai=True,
            project=config.PROJECT_ID,
            location=config.GEMINI_LOCATION,
        )
    return _client


def warm_up():
    _get_client()


def reset_client():
    """Forget the Gemini client (useful if client configuration changes)."""
    global _client
    _client = None


def _thinking_config():
    """Use the configured thinking setting for the selected Gemini model family."""
    if config.GEMINI_MODEL.startswith("gemini-2"):
        return types.ThinkingConfig(thinking_budget=config.GEMINI_THINKING_BUDGET)
    return types.ThinkingConfig(
        thinking_level=getattr(
            types.ThinkingLevel,
            config.GEMINI_THINKING_LEVEL.upper(),
        )
    )


def _log_usage(request_id, response, **fields):
    """Log token usage without allowing logging failures to affect generation."""
    try:
        usage = getattr(response, "usage_metadata", None)
        tokens_in = getattr(usage, "prompt_token_count", None) or 0
        tokens_out = getattr(usage, "candidates_token_count", None) or 0
        tokens_thoughts = getattr(usage, "thoughts_token_count", None) or 0
        tokens_total = getattr(usage, "total_token_count", None) or (
            tokens_in + tokens_out + tokens_thoughts
        )
        logger.info(
            request_id,
            "gemini_call",
            "Gemini usage",
            model=config.GEMINI_MODEL,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            tokens_thoughts=tokens_thoughts,
            tokens_total=tokens_total,
            **fields,
        )
    except Exception:
        pass


def _call_gemini(request_id, prompt, count):
    """Make one Gemini API call and parse its JSON array response."""
    # GEMINI_MAX_OUTPUT_TOKENS is a per-recipe allowance. Scale it to the number
    # requested so a multi-recipe JSON response is less likely to be truncated.
    max_output_tokens = config.GEMINI_MAX_OUTPUT_TOKENS * max(count, 1)

    logger.info(
        request_id,
        "gemini_call",
        "Starting single Gemini generation call",
        model=config.GEMINI_MODEL,
        location=config.GEMINI_LOCATION,
        requested_recipe_count=count,
        max_output_tokens=max_output_tokens,
        call_number=1,
    )
    with logger.timed(
        request_id,
        "gemini_call",
        model=config.GEMINI_MODEL,
        requested_recipe_count=count,
        max_output_tokens=max_output_tokens,
        call_number=1,
    ):
        response = _get_client().models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                safety_settings=SAFETY_SETTINGS,
                thinking_config=_thinking_config(),
                response_mime_type="application/json",
                response_schema=RECIPE_SCHEMA,
                max_output_tokens=max_output_tokens,
                http_options=types.HttpOptions(
                    timeout=int(config.GEMINI_CALL_TIMEOUT_SECONDS * 1000)
                ),
            ),
        )

    logger.info(
        request_id,
        "gemini_call",
        "Gemini response received",
        model=config.GEMINI_MODEL,
        requested_recipe_count=count,
        response_text_present=bool(getattr(response, "text", None)),
    )
    _log_usage(request_id, response, requested_recipe_count=count)
    reason = blocked_reason(response)
    if reason:
        raise SafetyBlocked(reason)

    try:
        data = json.loads(response.text or "null")
    except (json.JSONDecodeError, TypeError):
        logger.warning(request_id, "gemini_call", "Gemini returned invalid JSON")
        return []

    if not isinstance(data, list):
        logger.warning(
            request_id,
            "gemini_call",
            "Gemini response was not a recipe array",
            response_type=type(data).__name__,
        )
        return []

    return data


def generate_recipes(request_id, items, needed, exclude):
    """Generate the missing recipe count with one Gemini call, then validate once.

    If Gemini returns fewer valid recipes than requested, return the valid subset. No
    spare recipes, per-recipe parallel calls, or validation top-up calls are made here.
    """
    try:
        needed = int(needed)
    except (TypeError, ValueError):
        raise ValueError("The missing recipe count must be an integer")

    if needed <= 0:
        logger.info(request_id, "generation", "No recipes required; Gemini was not called")
        return []

    logger.info(
        request_id,
        "generation_started",
        "Preparing one Gemini request for missing recipes",
        requested_recipe_count=needed,
        input_item_count=len(items) if isinstance(items, list) else None,
        exclude_title_count=len(exclude) if isinstance(exclude, list) else None,
        generation_calls=1,
    )
    safe_items = clean_items(request_id, items)
    if not safe_items:
        logger.error(request_id, "input_guard", "No usable ingredients after input checks")
        return []

    exclude_titles, _, _ = exclude_parts(exclude)
    # Main-ingredient rule for the prompt (same rule is enforced again in keep_valid).
    mains = matcher.main_user_ingredients(matcher.user_ingredients(safe_items))
    main_items = [item for item in safe_items if matcher.normalize(item) in mains]
    if main_items and config.GENERATED_MIN_MAIN > 0:
        main_rule = ("Every recipe MUST use " + " or ".join(main_items) +
                     " as a main ingredient of the dish (not just a garnish).")
    else:
        main_rule = "Build every recipe around the given ingredients."
    # "Uses enough of the user's ingredients": named in the prompt (Gemini follows names far
    # better than "at least N"), and the same list is checked again in keep_valid.
    counted = counted_ingredients(matcher.user_ingredients(safe_items))
    min_use = required_count(len(counted))
    use_items = [item for item in safe_items if matcher.normalize(item) in counted] or safe_items
    if min_use >= len(use_items):
        use_rule = "Every recipe MUST use ALL of these: " + " and ".join(use_items) + "."
    else:
        use_rule = f"Every recipe MUST use at least {min_use} of these: " + ", ".join(use_items) + "."
    prompt = PROMPT.format(
        count=needed,
        items=", ".join(safe_items),
        exclude="; ".join(exclude_titles) or "none",
        min_use=min_use,
        use_items=", ".join(use_items),
        use_rule=use_rule,
        main_rule=main_rule,
    )

    try:
        raw_recipes = _call_gemini(request_id, prompt, needed)
    except SafetyBlocked as blocked:
        logger.error(
            request_id,
            "gemini_call",
            "Blocked by Gemini safety filters",
            reason=str(blocked),
        )
        return []

    with logger.timed(request_id, "guardrail_checks", returned=len(raw_recipes)):
        valid_recipes = keep_valid(
            request_id,
            raw_recipes,
            safe_items,
            exclude,
        )[:needed]

    logger.info(
        request_id,
        "recipe_validation",
        "Recipe generation validated",
        asked=needed,
        returned=len(raw_recipes),
        kept=len(valid_recipes),
        generation_calls=1,
    )
    return valid_recipes