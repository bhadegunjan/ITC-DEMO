"""
Why did the datastore return 0 (or few) recipes? For the top search results, shows the
match score, whether the recipe has the user's main ingredient, and what is missing.

Rule (shared/matcher.py): a recipe is shown when
  1. more than half of its main ingredients are in the user's list
     (salt, oil, water, sugar and everyday spices are ignored), and
  2. it contains the user's main ingredient (not onion/tomato/ginger/garlic/green chilli/coriander).

Run from the project folder (itc_recipes), venv active:
    python tests/why_no_match.py "Mutton,Onion,Tomato,Ginger,Garlic"
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
with open(os.path.join(ROOT, "env", "fetch.yaml"), encoding="utf-8") as f:
    for line in f:
        m = re.match(r'^([A-Z_]+):\s*"?(.*?)"?\s*$', line)
        if m:
            os.environ.setdefault(m.group(1), m.group(2))

from shared import config, matcher, responses   # noqa: E402
from recipe_fetch import search                  # noqa: E402

items = [i.strip() for i in (sys.argv[1] if len(sys.argv) > 1 else "Mutton,Onion,Tomato,Ginger,Garlic").split(",")]
user = matcher.user_ingredients(items)
main = matcher.main_user_ingredients(user)
found = search.search_recipes(responses.question(items), config.SEARCH_CANDIDATES)
print(f"\nUser ingredients: {user}")
print(f"Main ingredient(s): {main or 'none (only base items given)'}  -> a recipe must use "
      f"{matcher.required_main_hits(user)} of them")
print(f"Base ingredients: {', '.join(config.BASE_INGREDIENTS)}   "
      f"(unlisted base ignored: {config.IGNORE_UNLISTED_BASE})   threshold: more than {config.MATCH_THRESHOLD:.0%}, "
      f"or {config.TITLE_MATCH_THRESHOLD:.0%} if the dish is named after your main ingredient")
print(f"Search returned {len(found)} recipes.\n")

rows = []
for recipe in found:
    full = matcher.recipe_ingredients(recipe)
    names = matcher.scoring_ingredients(full, user)   # what counts for the score
    have = [n for n in names if any(matcher.same_ingredient(u, n) for u in user)]
    score = matcher.match_ratio(names, user)
    has_main = matcher.has_main_ingredient(full, user)
    hits = matcher.main_hits(full, user)
    limit = matcher.threshold_for(recipe, user)
    ok = score > limit and has_main
    rows.append((ok, hits, score, has_main, responses._first(recipe.get("recipeTitle")), names, have, limit))

need = matcher.required_main_hits(user)
rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
for ok, hits, score, has_main, title, names, have, limit in rows[:15]:
    why = "" if ok else (f"  <- uses only {hits} of your main ingredients (needs {need})" if not has_main
                         else f"  <- score not above {limit:.0%}")
    if limit < config.MATCH_THRESHOLD:
        why += f"  (named after your main ingredient: needs > {limit:.0%})"
    print(f"[{'PASS' if ok else 'fail'}] {score:4.0%}  main={hits}/{need}  {title}  "
          f"- {len(have)}/{len(names)}{why}")
    print(f"        has:     {', '.join(have) or '-'}")
    print(f"        missing: {', '.join(n for n in names if n not in have) or '-'}\n")
print(f"Recipes shown to the user: {sum(r[0] for r in rows)} of {len(rows)}\n")