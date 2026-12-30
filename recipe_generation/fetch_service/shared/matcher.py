"""
Ingredient cleaning and the "more than half" matching rule.

    normalize("Tomatoes (chopped)")              -> "tomato"
    normalize("Itc Master Chef Large Shrimps")   -> "shrimp"
    normalize("Turmeric powder (Haldi)")         -> "turmeric powder"

A datastore recipe matches when BOTH are true:
  1. more than half of its main ingredients are in the user's list
     (salt, oil, water, sugar AND everyday spices are ignored), and
  2. it uses at least MIN_MAIN_MATCHES (default 2) of the user's main ingredients - anything
     that is not a common base (onion, tomato, ginger, garlic, green chilli, coriander) or a
     spice - or all of them if the user has fewer.
     So a user with mutton does not get Palak Paneer just because both use onion and tomato.
"""
import re

from shared import config

# Ingredients that almost every recipe has; they never count for matching.
STAPLES = {"salt", "oil", "water", "sugar", "ice"}
STAPLE_LAST_WORDS = {"salt", "oil", "water", "sugar"}  # "olive oil", "brown sugar", ...

# Everyday spices and dry seasonings: they never count for matching (like salt and oil).
SPICE_WORDS = {
    "turmeric", "cumin", "garam", "masala", "cardamom", "clove", "cinnamon", "bay",
    "peppercorn", "asafoetida", "hing", "fennel", "saunf", "nutmeg", "mace", "ajwain",
    "carom", "kasuri", "paprika", "oregano", "chaat", "amchur", "anise", "saffron",
    "seasoning", "spice", "nigella", "kalonji", "curry", "mustard",
}
# Words that make "chilli", "pepper" or "coriander" a dry spice
DRY_SPICE_WORDS = {"powder", "flake", "kashmiri", "dried", "dry", "black", "white"}
NOT_SPICE = {"bell pepper", "mustard green", "green chilli", "coriander"}

# Common base ingredients (onion, tomato, ginger, garlic, ...) come from the setting
# BASE_INGREDIENTS in config.py, so the list can be changed without a code change.

# Brand names found in the datastore.
BRANDS = r"\b(itc master chef|master chef|aashirvaad|farmland|proactive)\b"

# Words that describe preparation or size, not the ingredient itself.
DESCRIPTORS = {
    "chopped", "finely", "roughly", "boiled", "steamed", "blanched", "pureed", "peeled",
    "grated", "diced", "sliced", "cubed", "crumbled", "melted", "fresh", "freshly",
    "large", "small", "medium", "boneless", "divided", "soaked", "frozen", "whole",
    "ground", "minced", "crushed", "roasted", "caramelised", "caramelized", "unsalted",
    "granulated", "plain", "all-purpose", "halve", "half", "slice", "piece", "chunk",
    "pod", "seed", "strand", "stick", "sprig", "heart",
}

# One word -> its standard name (applied to each word).
# Regional / Hindi names map to the English name used in the datastore, so "Seviyan" from
# API 2 matches a recipe that says "Vermicelli" (and Gemini recipes that say "vermicelli").
# Add new pairs here: the key is the singular, lower-case word.
WORD_SYNONYMS = {
    "chilly": "chilli", "chili": "chilli", "yogurt": "yoghurt", "curd": "yoghurt",
    "haldi": "turmeric", "jeera": "cumin", "dalchini": "cinnamon", "laung": "clove",
    "elaichi": "cardamom", "prawn": "shrimp", "cilantro": "coriander", "maida": "flour",
    "capsicum": "bell pepper",
    # vermicelli
    "seviyan": "vermicelli", "sevaiyan": "vermicelli", "sevian": "vermicelli",
    "sevai": "vermicelli", "sewai": "vermicelli", "semiya": "vermicelli", "semia": "vermicelli",
    # vegetables
    "aloo": "potato", "alu": "potato", "batata": "potato",
    "pyaz": "onion", "pyaaz": "onion", "kanda": "onion",
    "tamatar": "tomato", "adrak": "ginger", "lehsun": "garlic", "lahsun": "garlic", "lasun": "garlic",
    "dhania": "coriander", "kothimbir": "coriander", "palak": "spinach",
    "matar": "pea", "mutter": "pea", "gajar": "carrot", "baingan": "eggplant", "brinjal": "eggplant",
    "aubergine": "eggplant", "bhindi": "okra", "gobi": "cauliflower", "gobhi": "cauliflower",
    "kheera": "cucumber", "mooli": "radish", "kaddu": "pumpkin", "lauki": "bottle gourd",
    "doodhi": "bottle gourd", "dudhi": "bottle gourd", "karela": "bitter gourd",
    "khumb": "mushroom", "courgette": "zucchini", "nimbu": "lemon", "limbu": "lemon",
    "nariyal": "coconut",
    # dairy, meat, eggs
    "dahi": "yoghurt", "makhan": "butter", "murgh": "chicken", "murg": "chicken",
    "gosht": "mutton", "machli": "fish", "machhi": "fish", "macchi": "fish",
    "anda": "egg", "ande": "egg",
    # grains, flours, pulses
    "chawal": "rice", "besan": "gram flour", "atta": "wheat flour", "rava": "semolina",
    "rawa": "semolina", "sooji": "semolina", "suji": "semolina",
    "chole": "chickpea", "chhole": "chickpea", "rajma": "kidney bean",
}

# Whole name -> its standard name (applied after cleaning; keys are written AFTER the
# word synonyms above, e.g. "patta gobi" becomes "patta cauliflower" first).
NAME_SYNONYMS = {
    "greek yoghurt": "yoghurt", "hung yoghurt": "yoghurt", "bay": "bay leaf",
    "tej patta": "bay leaf", "garlic clove": "garlic",
    "patta cauliflower": "cabbage", "band cauliflower": "cabbage", "bandh cauliflower": "cabbage",
    "shimla mirch": "bell pepper", "hari mirch": "green chilli", "lal mirch": "red chilli",
    "lady finger": "okra", "ladyfinger": "okra", "lady s finger": "okra",
    "cottage cheese": "paneer",
    # whole names only, so "kasuri methi" (dried herb) and "chana dal" keep their own names
    "methi": "fenugreek", "chana": "chickpea", "kabuli chana": "chickpea", "safed chana": "chickpea",
}

# Words that end in "s" but are not plurals.
NO_SINGULAR = {"molasses", "hummus", "couscous", "asparagus", "citrus", "swiss"}

# Quantities and units, used when the ingredient name is hidden in the value
# (e.g. label "Finely Chopped", value "3 garlic cloves").
QUANTITY = r"[\d/½¼¾.]+|\b(cups?|tbsp|tsp|g|kg|ml|l|inch|pinch)\b"


def singular(word):
    """'tomatoes' -> 'tomato', 'leaves' -> 'leaf', 'chillies' -> 'chilly'."""
    if word in NO_SINGULAR or len(word) <= 3:
        return word
    if word.endswith("leaves"):
        return word[:-6] + "leaf"
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith("oes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def normalize(name):
    """Turn a raw ingredient label into a clean, standard name ('' if nothing is left)."""
    text = (name or "").lower()
    text = re.sub(r"\(.*?\)", " ", text)                 # drop "(chopped)", "(haldi)"
    text = re.split(r",| - | – | or ", text)[0]          # "Butter – Melted" -> "butter"
    text = re.sub(r"\bto taste\b|\bfor\b.*$", " ", text)  # "salt to taste", "oil for frying"
    text = re.sub(BRANDS, " ", text)
    text = re.sub(r"[^a-z\s-]", " ", text)               # keep letters, spaces, hyphens

    words = [WORD_SYNONYMS.get(singular(w), singular(w)) for w in text.split()]
    words = [w for w in words if w not in DESCRIPTORS]
    if len(words) > 1:
        words = [w for w in words if w != "leaf"]        # "spinach leaves" -> "spinach"

    words = [w for k, w in enumerate(words) if k == 0 or w != words[k - 1]]   # "kabuli chana" -> "chickpea"
    clean = " ".join(words)
    return NAME_SYNONYMS.get(clean, clean)


def is_staple(name):
    return name in STAPLES or name.split()[-1] in STAPLE_LAST_WORDS


def is_spice(name):
    """'turmeric powder', 'garam masala', 'red chilli powder' -> True; 'green chilli' -> False."""
    if not name or name in NOT_SPICE or name.startswith("bell pepper"):
        return False
    words = set(name.split())
    if words & SPICE_WORDS:
        return True
    if words & {"chilli", "pepper", "coriander"}:
        return bool(words & DRY_SPICE_WORDS) or "red chilli" in name
    return False


def is_base(name):
    """True if the name contains a base ingredient from BASE_INGREDIENTS as whole words:
    'garlic paste', 'red onion', 'ginger-garlic paste', 'green chilli' -> True."""
    text = " " + name.replace("-", " ") + " "
    return any(" " + base.replace("-", " ") + " " in text for base in config.BASE_INGREDIENTS)


def scoring_ingredients(recipe_names, user_names):
    """The recipe ingredients that count for the >50% score. With IGNORE_UNLISTED_BASE,
    base ingredients the user did not list are left out (like salt and spices)."""
    if not config.IGNORE_UNLISTED_BASE:
        return recipe_names
    return [r for r in recipe_names
            if not is_base(r) or any(same_ingredient(u, r) for u in user_names)]


def main_user_ingredients(user_names):
    """The user's ingredients that a recipe must contain (not base, not spice)."""
    return [u for u in user_names if not is_base(u) and not is_spice(u)]


def main_hits(recipe_names, user_names):
    """How many of the user's main ingredients the recipe uses."""
    return sum(1 for u in main_user_ingredients(user_names)
               if any(same_ingredient(u, r) for r in recipe_names))


def required_main_hits(user_names):
    """MIN_MAIN_MATCHES, or fewer if the user has fewer main ingredients
    ('Potato' alone -> 1; only base items/spices -> 0, nothing to require)."""
    return min(config.MIN_MAIN_MATCHES, len(main_user_ingredients(user_names)))


def has_main_ingredient(recipe_names, user_names):
    """True if the recipe uses enough of the user's main ingredients."""
    return main_hits(recipe_names, user_names) >= required_main_hits(user_names)


def missing_mains(recipe_names, user_names):
    """The recipe's MAIN ingredients (not base items, not spices; staples are already gone)
    that the user does not have: Creamy Garlic Chicken with Spinach for a shrimp, spinach and
    lemon user -> ['chicken breast', 'cream']."""
    return [r for r in recipe_names
            if not is_base(r) and not is_spice(r)
            and not any(same_ingredient(u, r) for u in user_names)]


def few_enough_missing(recipe_names, user_names):
    """True if the recipe misses at most MAX_MISSING_MAIN main ingredients (-1: rule off)."""
    if config.MAX_MISSING_MAIN < 0:
        return True
    return len(missing_mains(recipe_names, user_names)) <= config.MAX_MISSING_MAIN


def is_section_header(label, value):
    """Rows like 'For Streusel' or 'Ingredients for green layer' with no quantity."""
    text = label.lower()
    return not value and (text.startswith("for ") or "ingredient" in text)


def recipe_ingredients(recipe):
    """Main ingredient names of a datastore recipe (headers and staples removed)."""
    names = []
    for row in recipe.get("ingredientsList", []):
        label = (row.get("label") or "").strip()
        value = (row.get("value") or "").strip()
        if is_section_header(label, value):
            continue
        name = normalize(label)
        if not name and value:
            name = normalize(re.sub(QUANTITY, " ", value.lower()))
        if name and not is_staple(name) and not is_spice(name) and name not in names:
            names.append(name)
    return names


def user_ingredients(items):
    """Clean the user's list the same way (staples and duplicates removed)."""
    names = []
    for item in items:
        name = normalize(item)
        if name and not is_staple(name) and name not in names:
            names.append(name)
    return names


def same_ingredient(a, b):
    """True when one name contains the other as whole words: 'garlic' ~ 'garlic paste'."""
    return bool(
        re.search(rf"\b{re.escape(a)}\b", b) or re.search(rf"\b{re.escape(b)}\b", a)
    )


def match_ratio(recipe_names, user_names):
    """Share of the recipe's main ingredients that the user has (0.0 to 1.0)."""
    if not recipe_names:
        return 0.0
    hits = sum(1 for r in recipe_names if any(same_ingredient(u, r) for u in user_names))
    return hits / len(recipe_names)


def usage_ratio(recipe_names, user_names):
    """Share of the user's ingredients that a recipe uses (for AI recipes)."""
    if not user_names:
        return 1.0
    used = sum(1 for u in user_names if any(same_ingredient(u, r) for r in recipe_names))
    return used / len(user_names)


def _title(recipe):
    title = recipe.get("recipeTitle") or ""
    if isinstance(title, list):
        title = title[0] if title else ""
    return str(title).lower()


def named_after_main(recipe, user_names):
    """True if the recipe's title names one of the user's MAIN ingredients
    ('Vermicelli Upma' for a vermicelli user). Base items (onion, tomato...) do not count."""
    title = _title(recipe)
    return any(re.search(rf"\b{re.escape(m)}(e?s)?\b", title) for m in main_user_ingredients(user_names))


def threshold_for(recipe, user_names):
    """Lower threshold for a dish named after the user's main ingredient."""
    if named_after_main(recipe, user_names):
        return min(config.MATCH_THRESHOLD, config.TITLE_MATCH_THRESHOLD)
    return config.MATCH_THRESHOLD


def ranked_matches(candidates, items):
    """
    ALL datastore recipes with > threshold match, best first.
    The order is fixed for the same items, so round 2 can take the next page
    after round 1 without anything being stored.
    """
    user_names = user_ingredients(items)
    scored = []
    for recipe in candidates:
        names = recipe_ingredients(recipe)
        ratio = match_ratio(scoring_ingredients(names, user_names), user_names)
        if (ratio > threshold_for(recipe, user_names) and has_main_ingredient(names, user_names)
                and few_enough_missing(names, user_names)):
            scored.append((main_hits(names, user_names), ratio, recipe))
    # Best first: uses more of the user's main ingredients, then higher score.
    # Stable sort: ties keep Vertex AI Search's relevance order.
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [recipe for _, _, recipe in scored]


def select_matches(candidates, items, count):
    """Best `count` datastore recipes (first page)."""
    return ranked_matches(candidates, items)[:count]