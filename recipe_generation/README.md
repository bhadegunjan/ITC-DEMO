# ITC Foodies – API3 Recipes (v5: two Cloud Run services)

```
Frontend ──► itc-recipe-fetch ──(answers at once: datastore recipes)──► Frontend
                    │
                    └─ Cloud Task (only if fewer than 5 matched)
                                 ▼
                      itc-recipe-generate ── Gemini ──┬──► Webhook (teammate) ──► Frontend
                                                     └──► Firestore webhookdb/generated_recipes (backup)
```

## Folder structure

```
itc_recipes/
├── main.py                  entry points for both services
├── requirements.txt
├── recipe_fetch/            itc-recipe-fetch  (frontend calls it)
│   ├── handler.py           validation, routing (datastore / LLM), response, Cloud Task
│   └── search.py            Vertex AI Search datastore query
├── recipe_generate/         itc-recipe-generate  (Cloud Tasks calls it)
│   ├── handler.py           token check, generate, webhook + Firestore in parallel
│   ├── generator.py         Gemini calls (single / parallel mode)
│   ├── prompts.py           system instruction, prompts, JSON formats
│   ├── guardrails.py        safety settings, input/output checks, duplicate checks
│   ├── webhook.py           POST to the teammate's webhook
│   └── store.py             Firestore save (never overwrites)
├── shared/                  used by both services
│   ├── config.py            all settings (from env files)
│   ├── logger.py            JSON logs with request_id, step, duration_ms
│   ├── matcher.py           ingredient matching (>50% rule without spices + must have the main ingredient)
│   ├── responses.py         Response 1 / Response 2 formats
│   └── cloud_tasks.py             create Cloud Task / verify Cloud Tasks token
├── env/                     settings per service (NOT in Git, NOT uploaded)
│   ├── fetch.yaml
│   └── generate.yaml
└── tests/
    ├── test_offline.py      all flows with fake Google services (no GCP)
    ├── timing_test.py       real run: time of every step + totals, saved as CSV
    └── why_no_match.py      why a datastore recipe was or was not shown
```

The whole folder is deployed for both services (`--source .`); the entry point decides which
service it is, and each one loads only its own folder plus `shared/`.

| Service | Entry point | Called by | Settings |
|---|---|---|---|
| itc-recipe-fetch | `fetch_recipes` | Frontend (API key) | `env/fetch.yaml` |
| itc-recipe-generate | `generate_recipes` | Cloud Tasks only (OIDC token) | `env/generate.yaml` |

## Request / response

**First request**
```json
{"request_id": "abc123", "items": ["Mutton", "Onions", "Tomato"]}
```

**"Generate more"** (round 2, 3, 4; max 3 clicks)
```json
{"request_id": "abc123", "items": ["Mutton", "Onions", "Tomato"], "round": 2,
 "next_source": "datastore",
 "shown_recipe_ids": ["1219558788", "1219558790"],
 "shown_titles": ["Salli Boti", "Spicy Mutton Curry", "Mutton Sukka"]}
```
- `next_source`: copy it from the previous response.
- `shown_recipe_ids`: every datastore recipe already shown.
- `shown_titles`: every title already shown (datastore and AI).

**Response 1 (immediate)**
```json
{"question": "Mutton, Onions, Tomato ingredients", "request_id": "abc123", "round": 1,
 "Status": "partial", "Flag": "Existing-Datastore", "next_source": "llm",
 "requested_count": 5, "existing_count": 2, "generated_count": 0, "total_count": 2,
 "results": [{"recipe_id": "1219558788", "recipeTitle": "Salli Boti",
              "thumbnail": {"url": "https://...", "alt": "Salli Boti"}}]}
```
**Response 2** (sent to the webhook and stored in Firestore): full AI recipes, same format as before, plus `round`.

### Routing for "Generate more"
| Previous response | `next_source` | What happens |
|---|---|---|
| complete (all 5 from datastore) | `datastore` | search again, skip `shown_recipe_ids`; LLM fills any gap |
| partial (contained AI recipes) | `llm` | no search; reply at once, LLM makes all 5 |

The LLM never repeats anything in `shown_titles` or this batch, including the same dish under another
name (Murg Makhani = Butter Chicken).

Firestore documents: `abc123`, `abc123-r2`, `abc123-r3`, `abc123-r4` (one per batch, `webhook_status: null`).

## Speed (latency) settings
| Where | Setting | Effect |
|---|---|---|
| generate | `GENERATION_MODE: parallel` | one Gemini call per recipe, each a different style (curry, dry, rice, soup...), all started **at the same time**; no planning call |
| generate | `SPARE_RECIPES: 3` | 8 calls for 5 recipes; the **fastest 5 good ones** are used, slow ones are abandoned (more spares = fewer slow batches, but more simultaneous calls: watch for 429 errors) |
| generate | `TOP_UP_AFTER_SECONDS: 5` | if still short after 5 s, a second wave of calls starts at once instead of waiting for slow calls |
| generate | `GEMINI_MAX_OUTPUT_TOKENS: 1500` | caps one answer (one recipe in parallel mode; x5 in single mode); Gemini cannot ramble on |
| generate | max 12 ingredients / 8 short steps | fewer output tokens = faster answer (`also_known_as` is kept: it is what catches the same dish under another name, e.g. Murg Makhani = Butter Chicken) |
| generate | duplicate-task check runs **while** Gemini works | the Firestore "already saved?" check no longer delays the first Gemini call; it is still read before anything is delivered |
| generate | `GEMINI_CALL_TIMEOUT_SECONDS: 15` | one Gemini call is given up after 15 s (code default; set it in the env file to change) |
| generate | `GENERATION_DEADLINE_SECONDS: 25` | generation never waits longer than 25 s; recipes that arrived are used |
| generate | `GEMINI_THINKING_LEVEL: minimal` | least model "thinking" time (falls back to `low` by itself if the model rejects it) |
| generate | shorter recipe limits | at most 15 ingredients, 10 steps, 1-sentence description |
| generate | webhook + Firestore in parallel | delivery does not wait for the save |
| both | clients created at start-up | the first request does not pay for connecting to Google |
| both | `--min-instances 1` | no cold start |
| fetch | lazy imports | the fetch service never loads the Gemini library |
| fetch | `next_source: llm` | skips the datastore search when it has already run out |
| fetch | `ENQUEUE_IN_BACKGROUND: true` | the datastore answer is returned first, the Cloud Task is created right after (retried up to `ENQUEUE_ATTEMPTS`). **Needs `--no-cpu-throttling`** on the fetch deploy. Default `false` |

Every step logs a `TIMING` line with `duration_ms`; run `tests/timing_test.py` to see them all (section **Timing test**).

## Errors
- Gemini fails → 500 → Cloud Tasks retries (3 attempts); last attempt only logs `RECIPE_GENERATION_FAILED`.
- Webhook fails → logged; recipes are still in Firestore (backup for the webhook's retry).
- Webhook OK but Firestore fails (after 3 tries) → logged, **not retried**: the user already has the
  recipes, and a retry would send them a second, different batch.
- Both fail → 500 → Cloud Tasks retries (nothing was delivered, so no duplicate).
- A retry after a successful save is skipped (document already exists). So the webhook never gets
  the same batch twice; nothing is needed on the webhook side for this.

## Deploy (PowerShell, from this folder)

```powershell
$P = "quiet-terminal-422106"; $R = "asia-south1"
$SA = "recipe-webhook-sa-112@quiet-terminal-422106.iam.gserviceaccount.com"

# 1. Generate service (private)
gcloud run deploy itc-recipe-generate --source . --function generate_recipes `
  --base-image python312 --region $R --project $P --service-account $SA `
  --no-allow-unauthenticated --env-vars-file env/generate.yaml `
  --min-instances 1 --memory 1Gi --cpu 1 --timeout 600 --concurrency 20

# Copy the URL it prints. If it differs from WORKER_URL in both env files, fix them and redeploy.

# 2. Let Cloud Tasks (the service account) call it
gcloud run services add-iam-policy-binding itc-recipe-generate --region $R --project $P `
  --member "serviceAccount:$SA" --role roles/run.invoker

# 3. Fetch service (public, protected by API key)
#    --no-cpu-throttling keeps the CPU on after the response, which ENQUEUE_IN_BACKGROUND needs.
#    Turn ENQUEUE_IN_BACKGROUND on only after deploying with this flag (set it to "true" in env/fetch.yaml).
gcloud run deploy itc-recipe-fetch --source . --function fetch_recipes `
  --base-image python312 --region $R --project $P --service-account $SA `
  --allow-unauthenticated --env-vars-file env/fetch.yaml `
  --min-instances 1 --memory 1Gi --cpu 1 --timeout 60 --no-cpu-throttling
```
The queue `recipe-generation` and all service-account roles stay as they are.
Check before deploying: `python -c "import main"` and `python tests/test_offline.py`.

## Test after deploy
```powershell
$URL = "<itc-recipe-fetch URL>"; $KEY = "<API key>"
$body = @{request_id="t1"; items=@("Mutton","Onion","Tomato")} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri $URL -Headers @{"X-API-Key"=$KEY} -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```
Then check Firestore `webhookdb > generated_recipes > t1` (if Status was partial) and the
itc-recipe-generate logs. Until `WEBHOOK_URL` is set, the log shows "Webhook call failed" and the
recipes are still saved to Firestore.

## Local run (two terminals)
Run once first: `gcloud auth application-default login`. Both terminals in the `itc_recipes` folder, venv active.
```powershell
# Terminal 1 – generate service
Get-Content env\generate.yaml | ? { $_ -match '^([A-Z_]+):\s*"?(.*?)"?\s*$' } | % { Set-Item "env:$($matches[1])" $matches[2] }
$env:LOCAL_MODE = "true"; $env:TIMING_FILE = "$PWD\logs\timings.jsonl"
New-Item -ItemType Directory -Force logs | Out-Null
functions-framework --target generate_recipes --port 8081

# Terminal 2 – fetch service
Get-Content env\fetch.yaml | ? { $_ -match '^([A-Z_]+):\s*"?(.*?)"?\s*$' } | % { Set-Item "env:$($matches[1])" $matches[2] }
$env:LOCAL_MODE = "true"; $env:TIMING_FILE = "$PWD\logs\timings.jsonl"
$env:LOCAL_WORKER_URL = "http://127.0.0.1:8081/"
functions-framework --target fetch_recipes --port 8080
```
The first line loads that service's settings. `TIMING_FILE` makes both services write their step
times to one file for the timing test. Never put `LOCAL_MODE` or `TIMING_FILE` in the env files.
`env/`, `tests/`, `logs/` and `venv/` are not uploaded on deploy (`.gcloudignore`).

## Timing test
Runs the first request + 3 "Generate more" rounds, waits for each AI batch, and reports the time of
every step and the totals. Third terminal, `itc_recipes` folder:
```powershell
python tests/timing_test.py --local                                  # services running locally
python tests/timing_test.py --url https://itc-recipe-fetch-....run.app # deployed
# options: --items "Paneer,Tomato,Onion"  --rounds 4  --id myrun01
```
For each round it shows:

| Measured by | Step | Meaning |
|---|---|---|
| test (client) | `client_fetch_round_trip` | frontend → datastore response |
| test (client) | `client_ai_recipes_ready` | frontend → AI recipes saved in Firestore |
| fetch | `fetch_validate`, `datastore_search`, `datastore_match`, `enqueue_task`, `fetch_total` | each fetch step + fetch total |
| generate | `queue_wait` | Cloud Task waiting until the generate service starts |
| generate | `gemini_recipe` (one per style), `gemini_recipes_parallel` | each Gemini call + all calls together |
| generate | `guardrail_checks`, `generation_total` | checks; Gemini + checks total |
| generate | `webhook_post`, `firestore_save`, `deliver_and_store` | delivery steps |
| generate | `generate_total` | generate service total |
| both | `end_to_end_total` | frontend request arrived → AI recipes delivered/stored |

At the end it prints the whole test time and saves everything to `tests/results/timing_<id>.csv`
(opens in Excel). For a deployed run, the service times come from Cloud Logging, which can take
10–30 seconds to show up; the script waits for them. In Cloud Logging you can also filter
`jsonPayload.message="TIMING"`.

## For the webhook teammate
- POST body = Response 2 (JSON), including `request_id` and `round`.
- Optional auth: `WEBHOOK_API_KEY` header, or a Google ID token (`WEBHOOK_USE_ID_TOKEN: true`) for a private Cloud Run webhook.
- Backup copy: Firestore `webhookdb/generated_recipes/{request_id}` or `{request_id}-r{round}`; set `webhook_status` there.
