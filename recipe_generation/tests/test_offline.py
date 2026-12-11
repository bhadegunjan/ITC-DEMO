"""Run from the project folder:  python tests/test_offline.py
Offline tests for v5 with fake Vertex Search / Gemini / Firestore / Cloud Tasks / webhook."""
import json, os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _v in ("LOCAL_MODE", "TIMING_FILE", "LOCAL_WORKER_URL"):   # local-run settings must not leak in
    os.environ.pop(_v, None)
os.environ.update(API_KEY="k", WORKER_URL="https://gen.example/", WEBHOOK_URL="https://hook.example/",
                  TASKS_SERVICE_ACCOUNT="sa@x", PROJECT_ID="p")
import main
from shared import config, responses, cloud_tasks
from recipe_fetch import handler as fetch_service, search
from recipe_generate import handler as generate_service, generator, store, webhook

# ---------- fakes ----------
def ds(i, title, ings):
    return {"pageUid": [str(i)], "recipeTitle": [title],
            "thumbnailImage": {"fileReference": f"https://img/{i} a.jpg", "alt": ""},
            "ingredientsList": [{"label": x, "value": "1"} for x in ings]}
CATALOG = [ds(100 + i, f"Mutton Dish {i}", ["Mutton", "Onion", "Tomato"]) for i in range(7)]
search.search_recipes = lambda q, n: CATALOG

ENQUEUED, DB, HOOK = [], {}, []
cloud_tasks.enqueue_generation = lambda job: ENQUEUED.append(job)
store.recipes_exist = lambda d: d in DB
def save(d, payload):
    if d in DB: return False
    DB[d] = payload; return True
store.save_generated = save
def send(payload, delivery_id=None):
    time.sleep(0.3); HOOK.append(payload); return 200
webhook.send = send
cloud_tasks.is_from_cloud_tasks = lambda r: True

CALLS = []
_real_sleep = time.sleep      # later tests switch off time.sleep; the fake Gemini keeps real delays
# One fake answer per style slot (parallel mode writes one recipe per style).
def _r(title, extra, canonical=None, aka=()):
    return {"title": title, "canonical_name": canonical or title, "also_known_as": list(aka),
            "cooking_time": "30 minutes", "diet": "Non-Veg", "difficulty": "Easy",
            "ingredients": ["Mutton", "Onion", "Tomato", extra], "description": "Tasty.", "instructions": ["Cook it."]}
ANSWERS = [
    _r("Butter Chicken", "Pepper", aka=["Murg Makhani"]),
    _r("Murg Makhani", "Clove", canonical="Butter Chicken"),      # same dish, other name -> dropped
    _r("Mutton Dish 1", "Mint"),                                  # already shown -> dropped
    _r("Rogan Josh", "Chilli"),
    _r("Laal Maas", "Ginger"),                                    # SLOW call -> abandoned
    _r("Nalli Nihari", "Garlic"),
    _r("Mutton Sukka", "Cumin"),
]
EXTRA_DISHES = ["Kosha Mangsho", "Bhuna Gosht", "Dalcha", "Haleem", "Paya", "Keema Pav", "Mutton Pulao"]
SLOW_STYLE = 4
TOPUP_IDS = set()          # request ids where the first wave returns only duplicates
HEDGE_IDS = set()          # request ids where most first-wave calls are very slow
def fake_gemini(request_id, step, prompt, schema, timeout_seconds=None, **timing_fields):
    import random
    from recipe_generate.prompts import STYLE_SLOTS
    CALLS.append((step, time.time()))
    styles = list(STYLE_SLOTS); random.Random(request_id).shuffle(styles)
    i = styles.index(timing_fields["style"])          # position = order the calls were started
    if request_id in HEDGE_IDS:
        if i == 0:
            _real_sleep(0.1); return _r("Rogan Josh", "Chilli")
        if i < 7:
            _real_sleep(3); return _r(f"Slow Dish {i}", "Rice")          # slow wave-1 calls
        _real_sleep(0.1); return _r(EXTRA_DISHES[i - 7], ["Coconut", "Potato", "Spinach"][i % 3])
    if request_id in TOPUP_IDS:
        _real_sleep(0.2)
        return _r("Mutton Dish 1", "Mint") if i < 6 else _r(EXTRA_DISHES[i - 6], ["Rice", "Coconut", "Potato"][i % 3])
    _real_sleep(3 if i == SLOW_STYLE else 0.3)
    return dict(ANSWERS[i]) if i < len(ANSWERS) else _r(EXTRA_DISHES[i - len(ANSWERS)], "Rice")
generator._call_gemini = fake_gemini

class Req:
    def __init__(self, body, headers=None): self.method = "POST"; self._b = body; self.headers = {"X-API-Key": "k"} if headers is None else headers
    def get_json(self, silent=True): return self._b

ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)

items = ["Mutton", "Onion", "Tomato"]
# Round 1: 7 datastore matches -> 5 shown, complete, next_source datastore
r, code = fetch_service.handle(Req({"request_id": "abc", "items": items}))
check("round1 200 complete", code == 200 and r["Status"] == "complete" and r["next_source"] == "datastore")
check("slim fields only", set(r["results"][0]) == {"recipe_id", "recipeTitle", "thumbnail"})
check("thumbnail encoded", "%20" in r["results"][0]["thumbnail"]["url"])
check("no task when complete", not ENQUEUED)
shown_ids = [x["recipe_id"] for x in r["results"]]; shown_titles = [x["recipeTitle"] for x in r["results"]]

# Round 2: datastore -> 2 left, partial, next_source llm, task for 3
r2, _ = fetch_service.handle(Req({"request_id": "abc", "items": items, "round": 2, "next_source": "datastore",
                                   "shown_recipe_ids": shown_ids, "shown_titles": shown_titles}))
check("round2 skips shown ids", not set(x["recipe_id"] for x in r2["results"]) & set(shown_ids))
check("round2 partial + llm", r2["Status"] == "partial" and r2["next_source"] == "llm" and len(r2["results"]) == 2)
job = ENQUEUED[-1]
check("job doc id + missing", job["document_id"] == "abc-r2" and job["missing"] == 3)
check("job excludes all shown titles", set(shown_titles + [x["recipeTitle"] for x in r2["results"]]) <= set(job["exclude_titles"]))

# Round 3 with next_source llm: no search, all 5 to LLM
search.search_recipes = lambda q, n: (_ for _ in ()).throw(AssertionError("search must be skipped"))
r3, _ = fetch_service.handle(Req({"request_id": "abc", "items": items, "round": 3, "next_source": "llm",
                                   "shown_recipe_ids": shown_ids, "shown_titles": shown_titles}))
check("round3 skips datastore", r3["existing_count"] == 0 and ENQUEUED[-1]["missing"] == 5 and ENQUEUED[-1]["document_id"] == "abc-r3")

# Validation
_, c = fetch_service.handle(Req({"request_id": "abc", "items": items, "round": 5})); check("round 5 rejected", c == 400)
_, c = fetch_service.handle(Req({"request_id": "abc", "items": items, "round": 2, "next_source": "x"})); check("bad next_source rejected", c == 400)
_, c = fetch_service.handle(Req({"request_id": "abc", "items": items}, headers={})); check("api key enforced", c == 401)

# Generate service: parallel mode, webhook + Firestore in parallel
config.GENERATION_MODE = "parallel"
config.SPARE_RECIPES = 4               # 7 calls for 3 recipes: lets the test include duplicates + a slow call
config.GENERATION_DEADLINE_SECONDS = 2
job2 = dict(job)
t0 = time.time()
g, gc = generate_service.handle(Req(job2, headers={}))
elapsed = time.time() - t0
check("generate done", gc == 200 and g["status"] == "done" and g["generated_count"] == 3)
print("  AI titles:", [x["Title"] for x in DB.get("abc-r2", {}).get("results", [])], f"time={elapsed:.2f}s")
titles = [x["Title"] for x in DB["abc-r2"]["results"]]
check("same dish under two names kept only once", titles.count("Butter Chicken") + titles.count("Murg Makhani") == 1)
check("shown dish not regenerated", "Mutton Dish 1" not in titles)
recipe_starts = [t for s, t in CALLS if s == "gemini_recipe"]
check("recipe calls ran in parallel", max(recipe_starts) - min(recipe_starts) < 0.2)
check("slow Gemini call abandoned: done in ~one call (<1.0s)", elapsed < 1.0 and "Laal Maas" not in titles)
check("webhook got same payload as Firestore", HOOK and HOOK[-1]["results"] == DB["abc-r2"]["results"])
check("response 2 fields", DB["abc-r2"]["round"] == 2 and DB["abc-r2"]["Flag"] == "AI-generated")
g, _ = generate_service.handle(Req(job2, headers={})); check("duplicate task skipped", g["status"] == "skipped")

# Webhook down -> still stored
webhook.send = lambda p, *a: (_ for _ in ()).throw(ConnectionError("down"))
g, gc = generate_service.handle(Req(ENQUEUED[-1], headers={}))
check("webhook failure still stores", gc == 200 and "abc-r3" in DB and g["webhook_delivered"] is False)

# Firestore is saved BEFORE the webhook is called (the webhook service updates that document)
ORDER = []
real_save = store.save_generated
store.save_generated = lambda d, p: ORDER.append("save") or real_save(d, p)
webhook.send = lambda p, *a: ORDER.append("webhook") or HOOK.append(p) or 200
g, gc = generate_service.handle(Req({**ENQUEUED[-1], "document_id": "abc-order", "round": 3}, headers={}))
check("Firestore saved before the webhook is called", gc == 200 and ORDER == ["save", "webhook"])

# Firestore down -> 500 retry and the webhook is NOT called (nothing delivered, no second batch)
store.save_generated = lambda d, p: (_ for _ in ()).throw(RuntimeError("firestore down"))
generate_service.time.sleep = lambda s: None
before = len(HOOK)
g, gc = generate_service.handle(Req({**ENQUEUED[-1], "document_id": "abc-r4", "round": 4}, headers={}))
check("firestore down -> 500 retry, webhook not called", gc == 500 and len(HOOK) == before)

# Both down -> 500 so Cloud Tasks retries (nothing was delivered)
webhook.send = lambda p, *a: (_ for _ in ()).throw(ConnectionError("down"))
g, gc = generate_service.handle(Req({**ENQUEUED[-1], "document_id": "abc-r5"}, headers={}))
check("both down -> 500 retry", gc == 500)

# Top-up wave: wave 1 returns only duplicates -> wave 2 fills the batch
TOPUP_IDS.add("topup")
config.TOP_UP_MIN_SECONDS = 0; config.GENERATION_DEADLINE_SECONDS = 3
got = generator.generate_recipes("topup", items, 2, ["Mutton Dish 1"])
check("top-up wave fills a short batch", len(got) == 2 and all(r["title"] != "Mutton Dish 1" for r in got))
print("  top-up titles:", [r["title"] for r in got])

# Hedged top-up: wave 1 mostly slow -> top-up starts early and fills the batch without waiting
HEDGE_IDS.add("hedge")
config.TOP_UP_AFTER_SECONDS = 0.5; config.TOP_UP_MIN_SECONDS = 0; config.GENERATION_DEADLINE_SECONDS = 5
t0 = time.time()
got = generator.generate_recipes("hedge", items, 3, [])
check("top-up does not wait for slow calls (3 recipes in <1.5s)", len(got) == 3 and time.time() - t0 < 1.5)
print("  hedge titles:", [r["title"] for r in got], f"time={time.time() - t0:.2f}s")

# ---- Latency changes ----
# restore the working fakes (earlier tests broke them on purpose)
store.save_generated = save
webhook.send = send
config.SPARE_RECIPES = 2; config.TOP_UP_AFTER_SECONDS = 5; config.TOP_UP_MIN_SECONDS = 8
config.GENERATION_DEADLINE_SECONDS = 5

# 1. The "already saved?" check runs WHILE Gemini works (it does not delay the first Gemini call)
CHECK = {}
def slow_exists(d):
    CHECK["start"] = time.time(); _real_sleep(0.5); CHECK["end"] = time.time(); return d in DB
store.recipes_exist = slow_exists
CALLS.clear()
g, gc = generate_service.handle(Req({**job, "document_id": "lat1", "round": 1, "missing": 2}, headers={}))
first_gemini = min(t for s_, t in CALLS if s_ == "gemini_recipe")
check("latency: batch still generated + delivered", gc == 200 and g["status"] == "done" and "lat1" in DB)
check("latency: Firestore check overlaps Gemini (Gemini did not wait for it)",
      first_gemini - CHECK["start"] < 0.2 and CHECK["end"] > first_gemini)

# 2. A duplicate task is still never delivered twice (check is read before the webhook POST)
hooks_before, saved_before = len(HOOK), dict(DB)
g, gc = generate_service.handle(Req({**job, "document_id": "lat1", "round": 1, "missing": 2}, headers={}))
check("latency: duplicate task skipped, webhook NOT called again", g["status"] == "skipped" and len(HOOK) == hooks_before)
check("latency: duplicate task did not overwrite Firestore", DB["lat1"] is saved_before["lat1"])

# 3. If the Firestore check itself fails, generation continues (save never overwrites)
store.recipes_exist = lambda d: (_ for _ in ()).throw(RuntimeError("firestore down"))
g, gc = generate_service.handle(Req({**job, "document_id": "lat2", "round": 1, "missing": 2}, headers={}))
check("latency: failed Firestore check does not fail the batch", gc == 200 and g["status"] == "done")
store.recipes_exist = lambda d: d in DB

# 4. Cloud Task created in the background: the frontend answer does not wait for it
search.search_recipes = lambda q, n: CATALOG[:2]            # only 2 matches -> a task is needed
ENQ_TIMES, FAILS = [], {"left": 0}
def slow_enqueue(j):
    if FAILS["left"] > 0:
        FAILS["left"] -= 1; raise ConnectionError("tasks api down")
    _real_sleep(0.5); ENQ_TIMES.append(time.time()); ENQUEUED.append(j)
cloud_tasks.enqueue_generation = slow_enqueue
n_before = len(ENQUEUED)
t0 = time.time()
r, code = fetch_service.handle(Req({"request_id": "bg1", "items": items}))
answered = time.time() - t0
check("background enqueue OFF (default): answer waits for the task, as before", code == 200 and answered >= 0.5
      and len(ENQUEUED) == n_before + 1 and ENQUEUED[-1]["document_id"] == "bg1" and ENQUEUED[-1]["missing"] == 3)
n_before = len(ENQUEUED) - 1
config.ENQUEUE_IN_BACKGROUND = True
t0 = time.time()
r, code = fetch_service.handle(Req({"request_id": "bg2", "items": items}))
answered = time.time() - t0
check("background enqueue ON: frontend answered before the task was created (<0.3s)", code == 200 and answered < 0.3 and len(ENQUEUED) == n_before + 1)
_real_sleep(0.8)
check("background enqueue ON: task created afterwards", len(ENQUEUED) == n_before + 2 and ENQUEUED[-1]["document_id"] == "bg2")
FAILS["left"] = 2                                          # API fails twice, third try works
fetch_service.handle(Req({"request_id": "bg3", "items": items}))
_real_sleep(1.5)
check("background enqueue ON: failed task creation is retried", ENQUEUED[-1]["document_id"] == "bg3")
config.ENQUEUE_IN_BACKGROUND = False
cloud_tasks.enqueue_generation = lambda job: ENQUEUED.append(job)
search.search_recipes = lambda q, n: CATALOG

# 5. Shorter Gemini answers (12 ingredients, 8 short steps); also_known_as is kept for duplicate names.
#    Recipes without it (older answers) are still checked through title and canonical_name.
from recipe_generate import prompts, guardrails
slim = lambda title, canon, extra: {"title": title, "canonical_name": canon, "cooking_time": "30 minutes", "diet": "Non-Veg",
    "difficulty": "Easy", "ingredients": ["Mutton", "Onion", "Tomato", extra], "description": "x", "instructions": ["Cook."]}
kept = guardrails.keep_valid("t", [slim("Murg Makhani", "Butter Chicken", "Clove"), slim("Rogan Josh", "Rogan Josh", "Chilli")],
                             items, ["Butter Chicken"], quiet=True)
check("recipes without also_known_as pass; Murg Makhani = shown Butter Chicken is still dropped",
      [r["title"] for r in kept] == ["Rogan Josh"])

# Duplicate check: different dishes with the same base + spices are NOT duplicates
from recipe_generate import guardrails as g
B = g._ingredient_set({"ingredients": ["Mutton", "Basmati rice", "Onion", "Tomato", "Yoghurt", "Mint", "Ghee", "Garam masala", "Turmeric"]})
S = g._ingredient_set({"ingredients": ["Mutton", "Onion", "Tomato", "Coconut", "Curry leaves", "Black pepper", "Ginger", "Garlic", "Turmeric"]})
BC = g._ingredient_set({"ingredients": ["Chicken", "Butter", "Cream", "Cashew", "Tomato", "Kasuri methi", "Yoghurt"]})
MM = g._ingredient_set({"ingredients": ["Chicken", "Butter", "Cream", "Cashew", "Tomato", "Garam masala", "Yoghurt", "Onion"]})
check("Biryani and Sukka are different dishes", not g._same_ingredients(B, S))
check("Butter Chicken and Murg Makhani are the same dish", g._same_ingredients(BC, MM, ["chicken", "tomato"]))
VEG = ["potato", "cauliflower", "carrot", "pea", "onion", "tomato", "ginger", "garlic", "green chilli", "coriander"]
shorba = g._ingredient_set({"ingredients": ["Potato", "Cauliflower", "Carrot", "Peas", "Onion", "Tomato", "Water", "Cumin", "Black pepper"]})
handi = g._ingredient_set({"ingredients": ["Potato", "Cauliflower", "Carrot", "Peas", "Onion", "Tomato", "Yoghurt", "Cream", "Garam masala"]})
tandoori = g._ingredient_set({"ingredients": ["Potato", "Cauliflower", "Carrot", "Peas", "Yoghurt", "Lemon juice", "Kashmiri chilli powder"]})
check("Veg Shorba, Dum Handi, Tandoori Veg are different dishes",
      not g._same_ingredients(shorba, handi, VEG) and not g._same_ingredients(handi, tandoori, VEG) and not g._same_ingredients(shorba, tandoori, VEG))

# AI recipes: at least half of the user's ingredients, but never more than 4
check("required ingredients: 1->1, 3->2, 8->4, 17->4",
      [g.required_count(n) for n in (1, 3, 8, 17)] == [1, 2, 4, 4])

# Matching rule: spices ignored + must contain the user's main ingredient (real datastore cases)
from shared import matcher
def R(*labels): return {"ingredientsList": [{"label": l, "value": "1"} for l in labels]}
salli = R("Mutton", "Onion", "Tomato", "Ginger paste", "Garlic paste", "Green chilli", "Yoghurt", "Coriander powder",
          "Cumin powder", "Turmeric powder", "Red chilli powder", "Garam masala powder", "Bay leaf", "Clove",
          "Black peppercorns", "Malt vinegar", "Coriander", "Salt", "Oil")
palak = R("Spinach", "Paneer", "Onion", "Tomato", "Ginger paste", "Garlic paste", "Green chilli", "Cumin",
          "Turmeric powder", "Garam masala powder")
got = matcher.ranked_matches([palak, salli], ["Mutton", "Onion", "Tomato", "Ginger", "Garlic"])
check("Salli Boti matches mutton user (spices ignored)", salli in got)
check("Palak Paneer not shown to mutton user", palak not in got)
check("Palak Paneer still matches spinach+paneer user", palak in matcher.ranked_matches([palak], ["Spinach", "Paneer", "Onion", "Tomato"]))

# Common ingredients come from a setting; optional: unlisted base items do not count
def R2(*labels): return {"ingredientsList": [{"label": l, "value": "1"} for l in labels]}
aloo_gobi = R2("Potato", "Cauliflower florets", "Tomato", "Ginger paste", "Green chilli", "Coriander", "Turmeric powder")
veg = ["Cabbage", "Cucumber", "Garlic", "Onion", "Potato", "Tomato", "Zucchini", "Parsley"]
pc = ["Potato", "Cauliflower", "Garlic"]
check("Aloo Gobi hidden by default (2/6)", aloo_gobi not in matcher.ranked_matches([aloo_gobi], pc))
config.IGNORE_UNLISTED_BASE = True
check("Aloo Gobi shown when unlisted base items are ignored (2/2)", aloo_gobi in matcher.ranked_matches([aloo_gobi], pc))
config.IGNORE_UNLISTED_BASE = False
saved = config.BASE_INGREDIENTS
config.BASE_INGREDIENTS = saved + ["curry leaf"]
check("base list can be changed by setting", matcher.is_base("curry leaf") and matcher.is_base("garlic paste"))
config.BASE_INGREDIENTS = saved
check("ginger-garlic paste and green chilli paste are base", matcher.is_base("ginger-garlic paste") and matcher.is_base("green chilli paste"))

# A recipe must use enough of the user's MAIN ingredients (MIN_MAIN_MATCHES=2)
jeera = R2("Potato", "Green chilli", "Cumin seeds", "Turmeric powder")
mixveg = R2("Potato", "Cauliflower florets", "Carrot", "Green peas", "Onion", "Tomato", "Ginger paste", "Garlic paste")
config.IGNORE_UNLISTED_BASE = True
got = matcher.ranked_matches([jeera, mixveg, aloo_gobi], veg)
check("long list: potato-only dishes not shown (need 2 main items)", got == [])
check("'Potato' alone still gets Jeera Aloo", jeera in matcher.ranked_matches([jeera], ["Potato"]))
got = matcher.ranked_matches([jeera, aloo_gobi, mixveg], ["Potato", "Cauliflower", "Carrot", "Onion"])
check("ranked by main items used: Mix Veg (3) before Aloo Gobi (2); Jeera Aloo (1) out",
      got == [mixveg, aloo_gobi])
config.IGNORE_UNLISTED_BASE = False

# A dish named after the user's main ingredient needs only TITLE_MATCH_THRESHOLD (0.3)
config.IGNORE_UNLISTED_BASE = True
upma = R2("Vermicelli", "Onion", "Green peas", "Carrot", "Lemon juice", "Mustard seeds", "Curry leaves")
upma["recipeTitle"] = ["Vermicelli Upma"]
check("Vermicelli Upma shown for vermicelli+tomato+onion (2/5, named after vermicelli)",
      upma in matcher.ranked_matches([upma], ["Vermicelli", "Tomato", "Onion"]))
unnamed = dict(upma, recipeTitle=["Semiya Breakfast Bowl"])
check("same ingredients, title not naming the main ingredient: still needs > 50%",
      unnamed not in matcher.ranked_matches([unnamed], ["Vermicelli", "Tomato", "Onion"]))
pasta = R2("Pasta", "Tomato", "Garlic", "Onion", "Cheese", "Basil")
pasta["recipeTitle"] = "Creamy Tomato Garlic Pasta"
check("Pasta recipe shown for pasta+tomato (named after pasta)",
      pasta in matcher.ranked_matches([pasta], ["Pasta", "Tomato"]))
biryani = R2("Chicken", "Rice", "Yoghurt", "Fried onion", "Mint", "Saffron")
biryani["recipeTitle"] = "Chicken Biryani"
check("named dish with too little overlap still hidden (Chicken Biryani for chicken only, 1/5)",
      biryani not in matcher.ranked_matches([biryani], ["Chicken", "Tomato"]))
check("a base item in the title does not lower the bar ('Tomato' is base)",
      not matcher.named_after_main({"recipeTitle": "Tomato Soup"}, matcher.user_ingredients(["Tomato", "Carrot"])))
config.IGNORE_UNLISTED_BASE = False

# Webhook body: Response 2 wrapped with delivery_id + request_id (format of /deliver)
b = webhook.body({"request_id": "abc", "round": 2, "results": []}, "abc-r2")
check("webhook body = delivery_id + request_id + recipe_document_id + recipe_response",
      set(b) == {"delivery_id", "request_id", "recipe_document_id", "recipe_response"}
      and b["delivery_id"] == "abc-r2" and b["recipe_document_id"] == "abc-r2"
      and b["request_id"] == "abc" and b["recipe_response"]["round"] == 2)

# Same dish under another name is caught through also_known_as (Murg Makhani shown -> Butter Chicken dropped)
from recipe_generate import guardrails as g2
bc = {"title": "Butter Chicken", "canonical_name": "Butter Chicken", "also_known_as": ["Murg Makhani"],
      "cooking_time": "30 minutes", "diet": "Non-Veg", "difficulty": "Easy",
      "ingredients": ["Chicken", "Butter", "Tomato", "Cream", "Cashew"], "description": "x", "instructions": ["Cook"]}
check("alias catches a dish already shown under another name",
      not g2.keep_valid("t", [bc], ["Chicken", "Tomato", "Butter"], ["Murg Makhani"], quiet=True))
from recipe_generate.prompts import RECIPE_OBJECT_SCHEMA
check("schema asks for also_known_as", "also_known_as" in RECIPE_OBJECT_SCHEMA["required"])

# Single mode still works
config.GENERATION_MODE = "single"
generator._call_gemini = lambda *a, **k: [{"title": "Mutton Korma", "canonical_name": "Mutton Korma", "also_known_as": [],
    "cooking_time": "40 minutes", "diet": "Non-Veg", "difficulty": "Easy", "ingredients": ["Mutton", "Onion", "Tomato"],
    "description": "x", "instructions": ["Cook."]}]
check("single mode", len(generator.generate_recipes("z", items, 1, [])) == 1)

print("\nALL PASSED" if ok else "\nSOME FAILED")