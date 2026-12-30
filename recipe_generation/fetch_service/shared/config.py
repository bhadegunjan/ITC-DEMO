"""
All settings for both services (itc-recipe-fetch and itc-recipe-generate) in one place.
Values come from environment variables (see .env.fetch.yaml / .env.generate.yaml).
"""
import os

# --- GCP project ---
PROJECT_ID = os.getenv("PROJECT_ID", "")

# --- Local testing only: never set these in the .env files ---
# true = no real Cloud Task; the generate service is called in the background, without a token
LOCAL_MODE = os.getenv("LOCAL_MODE", "false").lower() == "true"
LOCAL_WORKER_URL = os.getenv("LOCAL_WORKER_URL", "http://127.0.0.1:8081/")

# --- Logging ---
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
# Local testing only: also write every step timing to this file (read by tests/timing_test.py)
TIMING_FILE = os.getenv("TIMING_FILE", "")

# --- Frontend security on the fetch service (empty = no API key check) ---
API_KEY = os.getenv("API_KEY", "")

# --- Recipe count: users cannot choose it; every request and every "Generate more" uses it ---
DEFAULT_RECIPE_COUNT = int(os.getenv("DEFAULT_RECIPE_COUNT", "3"))
# How many times the user may click "Generate more" (rounds 2..1+this).
MAX_GENERATE_MORE_ROUNDS = int(os.getenv("MAX_GENERATE_MORE_ROUNDS", "3"))

# --- Matching ---
# A datastore recipe is kept when MORE than this share of its main ingredients is in the user's list.
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.5"))
# A recipe NAMED after one of the user's main ingredients ("Vermicelli Upma" for a vermicelli
# user, "Tomato Garlic Pasta" for a pasta user) only needs a score above this lower threshold,
# so a few extra garnish/side items (lemon, carrot, peas) do not hide the obvious dish.
TITLE_MATCH_THRESHOLD = float(os.getenv("TITLE_MATCH_THRESHOLD", "0.3"))
# An AI recipe is kept when it uses AT LEAST this share of the user's ingredients.
GENERATED_MIN_RATIO = float(os.getenv("GENERATED_MIN_RATIO", "0.5"))
# ...but never more than this many (with 17 ingredients, "half" would mean 9 in one dish)
GENERATED_MAX_REQUIRED = int(os.getenv("GENERATED_MAX_REQUIRED", "4"))
# Common base ingredients (comma-separated). They count for the >50% score but are never
# the "main ingredient" a recipe must contain. Change with one command, no rebuild:
#   gcloud run services update itc-recipe-fetch --update-env-vars "^;^BASE_INGREDIENTS=onion,tomato,..."
# (use the same value on itc-recipe-generate: its duplicate check uses the list too)
BASE_INGREDIENTS = [i.strip().lower() for i in os.getenv(
    "BASE_INGREDIENTS",
    "onion,tomato,ginger,garlic,ginger-garlic,shallot,green chilli,coriander,spring onion",
).split(",") if i.strip()]
# true = base ingredients the user did NOT list are left out of the >50% score
# (like salt and spices), so recipes are not marked down for them
IGNORE_UNLISTED_BASE = os.getenv("IGNORE_UNLISTED_BASE", "false").lower() == "true"
# A datastore recipe must also use at least this many of the user's MAIN ingredients
# (fewer if the user has fewer). Stops a recipe built on one item (e.g. Jeera Aloo = potato)
# from showing for a long list like cabbage, cucumber, zucchini, potato...
MIN_MAIN_MATCHES = int(os.getenv("MIN_MAIN_MATCHES", "2"))
# How many of a recipe's MAIN ingredients may be missing from the user's list (base items like
# onion, tomato, garlic, spices, salt and oil never count). 1 = a recipe may need one extra main
# item (butter, cream...) but not two, so a chicken recipe is not shown to a shrimp user just
# because both use spinach and lemon. -1 = rule off (the behaviour before this setting).
MAX_MISSING_MAIN = int(os.getenv("MAX_MISSING_MAIN", "-1"))
# How many recipes to fetch from Vertex AI Search before scoring.
SEARCH_CANDIDATES = int(os.getenv("SEARCH_CANDIDATES", "50"))

# --- Vertex AI Search (datastore) ---
SEARCH_LOCATION = os.getenv("SEARCH_LOCATION", "in")
DATASTORE_ID = os.getenv("DATASTORE_ID", "")
SERVING_CONFIG = (
    f"projects/{PROJECT_ID}/locations/{SEARCH_LOCATION}/collections/default_collection/"
    f"dataStores/{DATASTORE_ID}/servingConfigs/default_search"
)

# --- Gemini (generate service) ---
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
GEMINI_LOCATION = os.getenv("GEMINI_LOCATION", "global")
# minimal / low / medium / high - lower = faster; recipes need little reasoning
# (if the model rejects "minimal", the code falls back to "low" by itself)
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "minimal")
# Gemini 2.x models only: thinking budget in tokens (0 = no thinking, fastest)
GEMINI_THINKING_BUDGET = int(os.getenv("GEMINI_THINKING_BUDGET", "0"))
# parallel = one call per recipe, all at the same time (fastest); single = one call for all
GENERATION_MODE = os.getenv("GENERATION_MODE", "parallel")
# Parallel mode starts this many extra recipe calls; the fastest good ones are used.
# More spares = fewer slow batches, but more simultaneous Gemini calls (watch for 429 quota errors).
SPARE_RECIPES = int(os.getenv("SPARE_RECIPES", "3"))
# Hard cap on one Gemini answer (thinking + JSON). A recipe is ~400-600 tokens; this stops a
# rambling answer from running long. Too low = cut-off JSON = wasted call.
GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "1500"))
# One Gemini call is given up after this many seconds
GEMINI_CALL_TIMEOUT_SECONDS = int(os.getenv("GEMINI_CALL_TIMEOUT_SECONDS", "15"))
# Parallel mode: stop waiting after this many seconds and use the recipes that arrived
GENERATION_DEADLINE_SECONDS = int(os.getenv("GENERATION_DEADLINE_SECONDS", "25"))
# Parallel mode: if still short after this many seconds, start the top-up wave at once
# (do not wait for a few slow Gemini calls)
TOP_UP_AFTER_SECONDS = float(os.getenv("TOP_UP_AFTER_SECONDS", "5"))
# ...but only if at least this many seconds are left before the deadline
TOP_UP_MIN_SECONDS = int(os.getenv("TOP_UP_MIN_SECONDS", "8"))

# --- Firestore (generate service) ---
FIRESTORE_DATABASE = os.getenv("FIRESTORE_DATABASE", "webhookdb")
GENERATED_COLLECTION = os.getenv("GENERATED_COLLECTION", "generated_recipes")
FIRESTORE_SAVE_ATTEMPTS = int(os.getenv("FIRESTORE_SAVE_ATTEMPTS", "3"))

# --- Webhook (generate service sends AI recipes here; the webhook delivers them to the frontend) ---
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")
# Optional auth: an API key header, and/or a Google ID token (if the webhook is a private Cloud Run service)
WEBHOOK_API_KEY = os.getenv("WEBHOOK_API_KEY", "")
WEBHOOK_API_KEY_HEADER = os.getenv("WEBHOOK_API_KEY_HEADER", "X-API-Key")
WEBHOOK_USE_ID_TOKEN = os.getenv("WEBHOOK_USE_ID_TOKEN", "false").lower() == "true"
WEBHOOK_TIMEOUT_SECONDS = int(os.getenv("WEBHOOK_TIMEOUT_SECONDS", "10"))

# --- Fetch service: create the Cloud Task AFTER answering the frontend ---
# true = the datastore answer is returned at once and the Cloud Task is created in the background
# (saves the enqueue time, 200-400 ms, from the frontend wait). REQUIRES the fetch service to be
# deployed with --no-cpu-throttling, otherwise Cloud Run pauses the background thread.
ENQUEUE_IN_BACKGROUND = os.getenv("ENQUEUE_IN_BACKGROUND", "false").lower() == "true"
# Tries to create the Cloud Task in background mode (the task name makes a retry safe)
ENQUEUE_ATTEMPTS = int(os.getenv("ENQUEUE_ATTEMPTS", "3"))

# --- Cloud Tasks (fetch service -> generate service) ---
TASKS_LOCATION = os.getenv("TASKS_LOCATION", "asia-south1")
TASKS_QUEUE = os.getenv("TASKS_QUEUE", "recipe-generation")
# URL of the itc-recipe-generate service (task target and token audience)
WORKER_URL = os.getenv("WORKER_URL", "")
# Service account Cloud Tasks uses to sign its OIDC token.
TASKS_SERVICE_ACCOUNT = os.getenv("TASKS_SERVICE_ACCOUNT", "")
# Must match the queue's --max-attempts setting.
MAX_TASK_ATTEMPTS = int(os.getenv("MAX_TASK_ATTEMPTS", "3"))
# How long Cloud Tasks waits for the generate service to answer (seconds).
TASK_DEADLINE_SECONDS = int(os.getenv("TASK_DEADLINE_SECONDS", "600"))