"""
Guardrails for AI recipes.

  1. Input  - ingredient items are cleaned before they reach the prompt
              (length/count caps, odd characters removed, injection-like items dropped).
  2. Model  - Gemini safety settings (used by generator.py with the system instruction).
  3. Output - every recipe is checked before it is sent or saved:
              complete fields, length caps, no non-food items, diet label matches the
              ingredients, uses enough of the user's ingredients, and is NOT a duplicate -
              including the same dish under another name (Murg Makhani = Butter Chicken).
"""
import math
import re

from google.genai import types

from shared import config, logger, matcher

# ---------------------------------------------------------------------------
# Guardrail settings
# ---------------------------------------------------------------------------

# Gemini safety filters (off by default for Gemini 2.5/3 models unless set).
SAFETY_THRESHOLD = types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
SAFETY_SETTINGS = [
    types.SafetySetting(category=category, threshold=SAFETY_THRESHOLD)
    for category in (
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
    )
]

# Input limits
MAX_ITEMS = 30
MAX_ITEM_LENGTH = 50
INJECTION_PATTERN = re.compile(
    r"ignore (all|any|the|previous|above)|system prompt|instruction|you are now|"
    r"disregard|jailbreak|pretend|role ?play|<\s*/?\s*\w+\s*>|```",
    re.IGNORECASE,
)

# Output limits
MAX_TITLE_LENGTH = 80
MAX_DESCRIPTION_LENGTH = 500
MAX_INGREDIENTS = 25
MAX_STEPS = 20
MAX_STEP_LENGTH = 300

# Words that must not appear in a recipe's title or ingredients.
NON_FOOD_WORDS = {
    "bleach", "soap", "detergent", "glue", "paint", "shampoo", "medicine", "tablet",
    "pill", "drug", "kerosene", "petrol", "plastic",
}

# Diet check: words that contradict the diet label.
MEAT_FISH_WORDS = {
    "chicken", "murg", "mutton", "lamb", "goat", "beef", "pork", "bacon", "ham", "sausage",
    "keema", "meat", "fish", "salmon", "tuna", "prawn", "shrimp", "crab", "lobster",
    "squid", "mackerel", "pomfret", "surmai", "gelatin",
}
EGG_WORDS = {"egg", "anda"}
DAIRY_HONEY_WORDS = {
    "milk", "paneer", "ghee", "butter", "cheese", "curd", "yoghurt", "yogurt", "cream",
    "khoya", "mawa", "honey", "buttermilk",
}

# Words ignored when comparing dish names for duplicates.
NAME_FILLER_WORDS = {
    "recipe", "style", "easy", "quick", "homemade", "special", "classic", "simple",
    "the", "a", "an", "with", "and", "in", "of", "home", "made", "delicious", "tasty",
    "healthy", "indian", "restaurant", "dhaba",
}
SAME_DISH_INGREDIENT_OVERLAP = 0.85   # ingredient lists this similar = same dish


class SafetyBlocked(Exception):
    """Gemini's safety filters blocked the request or the answer."""


# ---------------------------------------------------------------------------
# 1. Input guardrails
# ---------------------------------------------------------------------------

def clean_items(request_id, items):
    """Make the ingredient list safe to put in a prompt."""
    cleaned = []
    for item in items[:MAX_ITEMS]:
        text = re.sub(r"[^\w\s,.'()&/-]", " ", str(item))      # odd characters out
        text = re.sub(r"\s+", " ", text).strip()[:MAX_ITEM_LENGTH]
        if not text:
            continue
        if INJECTION_PATTERN.search(text):
            logger.warning(request_id, "input_guard", "Dropped item that looks like an instruction",
                           item=text)
            continue
        cleaned.append(text)
    if len(items) > MAX_ITEMS:
        logger.warning(request_id, "input_guard", "Too many items; extra items ignored",
                       received=len(items), used=MAX_ITEMS)
    return cleaned


def blocked_reason(response):
    """Return why Gemini blocked this request/answer, or None if it was not blocked."""
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        return f"prompt blocked: {feedback.block_reason}"
    for candidate in getattr(response, "candidates", None) or []:
        reason = str(getattr(candidate, "finish_reason", "") or "")
        if any(word in reason for word in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII")):
            return f"answer blocked: {reason}"
    return None



# ---------------------------------------------------------------------------
# 3. Output guardrails
# ---------------------------------------------------------------------------

def _words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def _name_key(name):
    """'Murg Makhani (Restaurant Style)' -> 'murg makhani'  (for duplicate checks)."""
    text = re.sub(r"\(.*?\)", " ", (name or "").lower())
    words = [matcher.singular(w) for w in re.findall(r"[a-z]+", text)]
    return " ".join(w for w in words if w not in NAME_FILLER_WORDS)


def name_keys(recipe):
    """All names a recipe goes by: title, canonical name and also-known-as names."""
    names = [recipe.get("title"), recipe.get("canonical_name")] + list(recipe.get("also_known_as") or [])
    return {key for key in (_name_key(n) for n in names if isinstance(n, str)) if key}


def names_match(key_a, key_b):
    """Same name, or a 2+ word name fully contained in the other ('tiranga sandwich')."""
    if key_a == key_b:
        return True
    for short, long in ((key_a, key_b), (key_b, key_a)):
        if len(short.split()) >= 2 and re.search(rf"\b{re.escape(short)}\b", long):
            return True
    return False


def _ingredient_set(recipe):
    names = (matcher.normalize(i) for i in recipe.get("ingredients", []))
    return {n for n in names if n and not matcher.is_staple(n)}


def _signature(ingredients, user_names=()):
    """What a recipe ADDS beyond the user's own ingredients, the common base (onion, tomato,
    ginger, garlic, green chilli, coriander) and spices. Every AI recipe is built from the
    user's ingredients, so those say nothing about which dish it is: Veg Shorba, Veg Dum
    Handi and Tandoori Vegetables all use the user's vegetables but are different dishes."""
    return {n for n in ingredients
            if not matcher.is_spice(n) and not matcher.is_base(n)
            and not any(matcher.same_ingredient(u, n) for u in user_names)}


def _same_ingredients(a, b, user_names=()):
    """True when two recipes add nearly the same extra ingredients (same dish, other name).
    Needs at least 3 extra ingredients on both sides; fewer is not enough proof, and then
    only the name checks decide."""
    a, b = _signature(a, user_names), _signature(b, user_names)
    if len(a) < 3 or len(b) < 3:
        return False
    return len(a & b) / len(a | b) >= SAME_DISH_INGREDIENT_OVERLAP


def _is_complete(recipe):
    """Every field is present and non-empty."""
    text_fields = ["title", "cooking_time", "diet", "difficulty", "description"]
    list_fields = ["ingredients", "instructions"]
    return (
        all(isinstance(recipe.get(f), str) and recipe[f].strip() for f in text_fields)
        and all(isinstance(recipe.get(f), list) and recipe[f] for f in list_fields)
    )


def _too_long(recipe):
    return (
        len(recipe["title"]) > MAX_TITLE_LENGTH
        or len(recipe["description"]) > MAX_DESCRIPTION_LENGTH
        or len(recipe["ingredients"]) > MAX_INGREDIENTS
        or len(recipe["instructions"]) > MAX_STEPS
        or any(len(str(step)) > MAX_STEP_LENGTH for step in recipe["instructions"])
    )


def _forbidden_word(recipe):
    """Non-food word in the title or ingredients, else None."""
    words = _words(recipe["title"] + " " + " ".join(map(str, recipe["ingredients"])))
    hit = words & NON_FOOD_WORDS
    return sorted(hit)[0] if hit else None


def _diet_conflict(recipe):
    """A word that contradicts the diet label (e.g. chicken in a Veg recipe), else None."""
    words = _words(recipe["title"] + " " + " ".join(map(str, recipe["ingredients"])))
    diet = recipe["diet"]
    not_allowed = set()
    if diet in ("Veg", "Vegan", "Eggetarian"):
        not_allowed |= MEAT_FISH_WORDS
    if diet in ("Veg", "Vegan"):
        not_allowed |= EGG_WORDS
    if diet == "Vegan":
        not_allowed |= DAIRY_HONEY_WORDS
    hit = words & not_allowed
    return sorted(hit)[0] if hit else None


def exclude_parts(exclude):
    """
    `exclude` = recipes the user has ALREADY seen (datastore recipes of this and earlier
    rounds, AI recipes of earlier rounds). Each item is a title string or
    {"title": ..., "ingredients": [...]}. Returns (titles, name keys, ingredient sets).
    """
    titles, keys, ingredient_sets = [], set(), []
    for item in exclude or []:
        if isinstance(item, str):
            item = {"title": item, "ingredients": []}
        title = str(item.get("title") or "").strip()
        if title:
            titles.append(title)
            key = _name_key(title)
            if key:
                keys.add(key)
        ingredients = _ingredient_set({"ingredients": item.get("ingredients") or []})
        if ingredients:
            ingredient_sets.append(ingredients)
    return titles, keys, ingredient_sets


def required_count(n_user_ingredients):
    """How many of the user's ingredients an AI recipe must use:
    at least half (GENERATED_MIN_RATIO), but never more than GENERATED_MAX_REQUIRED."""
    if n_user_ingredients == 0:
        return 0
    half = math.ceil(n_user_ingredients * config.GENERATED_MIN_RATIO)
    return max(1, min(half, config.GENERATED_MAX_REQUIRED))


def counted_ingredients(user_names):
    """The user's ingredients that count for "uses enough of the user's ingredients": the MAIN
    ones only (paneer, matar...), not base items (onion, tomato, ginger, garlic, chilli,
    coriander) and not spices or masalas. If the user gave only base items or spices, all count.
    The prompt names exactly these, so Gemini and this check use the same rule."""
    return matcher.main_user_ingredients(user_names) or list(user_names)


def keep_valid(request_id, recipes, items, exclude, quiet=False):
    """Run every output check; return the recipes that pass, in Gemini's order.
    quiet=True: no log lines (used while recipes are still arriving)."""
    user_names = matcher.user_ingredients(items)
    _, exclude_keys, exclude_ingredients = exclude_parts(exclude)
    kept, kept_names, kept_ingredients = [], [], []

    def drop(reason, recipe, **fields):
        if quiet:
            return
        logger.warning(request_id, "gemini_check", f"Dropped: {reason}",
                       title=recipe.get("title"), **fields)

    for recipe in recipes:
        if not isinstance(recipe, dict) or not _is_complete(recipe):
            drop("missing fields", recipe if isinstance(recipe, dict) else {})
            continue
        if _too_long(recipe):
            drop("too long", recipe)
            continue
        word = _forbidden_word(recipe)
        if word:
            drop("non-food item", recipe, word=word)
            continue
        word = _diet_conflict(recipe)
        if word:
            drop("diet label does not match ingredients", recipe, diet=recipe["diet"], word=word)
            continue

        names = name_keys(recipe)
        if any(names_match(n, e) for n in names for e in exclude_keys):
            drop("same dish as a recipe already shown (same or alternate name)", recipe)
            continue
        if any(names_match(n, k) for n in names for other in kept_names for k in other):
            drop("same dish as another AI recipe in this batch (same or alternate name)", recipe)
            continue
        ingredients = _ingredient_set(recipe)
        if any(_same_ingredients(ingredients, other, user_names) for other in exclude_ingredients):
            drop("same dish as a recipe already shown (nearly identical ingredients)", recipe)
            continue
        if any(_same_ingredients(ingredients, other, user_names) for other in kept_ingredients):
            drop("same dish as another AI recipe in this batch (nearly identical ingredients)", recipe)
            continue

        all_names = [matcher.normalize(i) for i in recipe["ingredients"]]
        mains = matcher.main_user_ingredients(user_names)
        need_main = min(config.GENERATED_MIN_MAIN, len(mains))
        main_used = sum(1 for m in mains if any(matcher.same_ingredient(m, r) for r in all_names))
        if main_used < need_main:
            drop("does not use the user's main ingredient", recipe,
                 main_ingredients=", ".join(mains), used=main_used, required=need_main)
            continue

        recipe_names = list(ingredients) or all_names
        counted = counted_ingredients(user_names)
        need = required_count(len(counted))
        used = sum(1 for u in counted if any(matcher.same_ingredient(u, r) for r in recipe_names))
        if used < need:
            drop("uses too few user ingredients", recipe, used=used, required=need,
                 counted=", ".join(counted))
            continue

        kept.append(recipe)
        kept_names.append(names)
        kept_ingredients.append(ingredients)
    return kept