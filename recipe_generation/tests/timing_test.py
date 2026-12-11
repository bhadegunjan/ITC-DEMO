"""
Timing test: runs a first request + every "Generate more" round and reports how long
EVERY step took, plus the totals.

Run from the project folder (itc_recipes):

  Local (both services running on your machine, see README):
      python tests/timing_test.py --local
  Deployed:
      python tests/timing_test.py --url https://itc-recipe-fetch-....run.app

Options:
  --items "Mutton,Onion,Tomato"   ingredients to test with
  --rounds 4                       1 = first request only; 4 = first + 3 "Generate more"
  --id myrun01                     request_id (default: a new one each run)

What it measures
  Measured by this script (what the frontend would feel):
    fetch round trip       request sent -> datastore response received
    AI recipes ready       request sent -> AI recipes saved in Firestore
  Measured inside the services (from the TIMING log lines):
    every step: datastore search, matching, Cloud Task, queue wait, each Gemini call,
    guardrail checks, webhook, Firestore save, service totals and the end-to-end total.

The report is printed and saved to tests/results/timing_<request_id>.csv
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import uuid

import requests
from google.cloud import firestore

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TIMING_FILE = os.path.join(ROOT, "logs", "timings.jsonl")

# Steps in the order they happen, with a plain description.
STEPS = [
    ("fetch_validate", "fetch", "check the request"),
    ("datastore_search", "fetch", "Vertex AI Search query"),
    ("datastore_match", "fetch", "ingredient matching (>50% rule)"),
    ("enqueue_task", "fetch", "create the Cloud Task"),
    ("fetch_total", "fetch", "FETCH SERVICE TOTAL"),
    ("queue_wait", "generate", "Cloud Task waiting until the generate service starts"),
    ("firestore_check", "generate", "check the batch is not already saved"),
    ("gemini_recipe", "generate", "Gemini: write one recipe"),
    ("gemini_recipes_parallel", "generate", "Gemini: all calls together (stops when enough are good)"),
    ("gemini_call", "generate", "Gemini: all recipes (single call)"),
    ("guardrail_checks", "generate", "guardrails + duplicate checks"),
    ("generation_total", "generate", "generation total (Gemini + checks)"),
    ("webhook_post", "generate", "send to webhook"),
    ("firestore_save", "generate", "save to Firestore"),
    ("deliver_and_store", "generate", "webhook + Firestore (together)"),
    ("generate_total", "generate", "GENERATE SERVICE TOTAL"),
    ("end_to_end_total", "server", "END TO END (request arrived -> AI recipes delivered/stored)"),
]
STEP_ORDER = {name: i for i, (name, _, _) in enumerate(STEPS)}
STEP_INFO = {name: (svc, desc) for name, svc, desc in STEPS}


def read_env_file(name):
    """Read simple KEY: "value" lines from env/<name>.yaml (no extra library needed)."""
    values = {}
    path = os.path.join(ROOT, "env", f"{name}.yaml")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r'^([A-Z_]+):\s*"?(.*?)"?\s*$', line)
                if m:
                    values[m.group(1)] = m.group(2)
    return values


def batch_id(request_id, round_no):
    return request_id if round_no == 1 else f"{request_id}-r{round_no}"


def wait_for_ai_recipes(db, collection, doc_id, started, timeout):
    """Poll Firestore until the AI recipes of this batch are saved. Returns (ms, titles)."""
    ref = db.collection(collection).document(doc_id)
    while time.time() - started < timeout:
        snap = ref.get()
        if snap.exists:
            ms = (time.time() - started) * 1000
            titles = [r.get("Title") for r in (snap.to_dict().get("results") or []) if r.get("Title")]
            return ms, titles
        time.sleep(0.25)
    return None, []


def server_timings_local(path, ids):
    rows = []
    if not os.path.exists(path):
        print(f"\n[!] No timing file at {path}. Start both services with TIMING_FILE set (see README).")
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("request_id") in ids:
                rows.append(entry)
    return rows


def server_timings_cloud(project, ids, expect_end_to_end, max_wait=90):
    """Read TIMING lines from Cloud Logging through its API (logs take ~10-30 s to arrive)."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/logging.read"])
    session = AuthorizedSession(credentials)
    id_filter = " OR ".join(f'jsonPayload.request_id="{i}"' for i in ids)
    log_filter = (f'resource.type="cloud_run_revision" AND jsonPayload.message="TIMING" '
                  f'AND ({id_filter}) AND timestamp>="{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 7200))}"')
    print("Reading service timings from Cloud Logging", end="", flush=True)
    deadline = time.time() + max_wait
    rows = []
    while time.time() < deadline:
        try:
            resp = session.post("https://logging.googleapis.com/v2/entries:list", json={
                "resourceNames": [f"projects/{project}"], "filter": log_filter, "pageSize": 1000})
            resp.raise_for_status()
        except Exception as error:
            print(f"\n[!] Could not read Cloud Logging: {error}")
            return rows
        rows = [e.get("jsonPayload", {}) for e in resp.json().get("entries", [])]
        found = {r.get("request_id") for r in rows if r.get("step") == "end_to_end_total"}
        if expect_end_to_end <= found:
            break
        print(".", end="", flush=True)
        time.sleep(10)
    print()
    return rows


def fmt(ms):
    if ms is None:
        return "-"
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"


def main():
    parser = argparse.ArgumentParser(description="Time every step of the recipe flow.")
    parser.add_argument("--url", help="itc-recipe-fetch URL (deployed)")
    parser.add_argument("--local", action="store_true", help="test the services running locally")
    parser.add_argument("--items", default="Mutton,Onion,Tomato,Ginger,Garlic")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--id", default=None)
    parser.add_argument("--key", default=None, help="API key (default: from env/fetch.yaml)")
    parser.add_argument("--timing-file", default=os.getenv("TIMING_FILE", DEFAULT_TIMING_FILE))
    parser.add_argument("--timeout", type=int, default=180, help="max seconds to wait for AI recipes")
    args = parser.parse_args()
    if not args.url and not args.local:
        parser.error("give --url <fetch service URL> or --local")

    fetch_env, gen_env = read_env_file("fetch"), read_env_file("generate")
    url = args.url or "http://127.0.0.1:8080"
    key = args.key or fetch_env.get("API_KEY", "")
    project = fetch_env.get("PROJECT_ID") or gen_env.get("PROJECT_ID")
    db = firestore.Client(project=project, database=gen_env.get("FIRESTORE_DATABASE", "webhookdb"))
    collection = gen_env.get("GENERATED_COLLECTION", "generated_recipes")
    request_id = args.id or "timing-" + uuid.uuid4().hex[:8]
    items = [i.strip() for i in args.items.split(",") if i.strip()]

    print(f"\nrequest_id: {request_id}   items: {', '.join(items)}   rounds: {args.rounds}")
    print(f"target: {url}\n")

    test_start = time.time()
    shown_ids, shown_titles, next_source = [], [], "datastore"
    client_rows, batch_ids, ai_batches = [], [], set()

    for round_no in range(1, args.rounds + 1):
        body = {"request_id": request_id, "items": items}
        if round_no > 1:
            body.update(round=round_no, next_source=next_source,
                        shown_recipe_ids=shown_ids, shown_titles=shown_titles)
        bid = batch_id(request_id, round_no)
        batch_ids.append(bid)

        started = time.time()
        resp = requests.post(url, json=body, headers={"X-API-Key": key}, timeout=120)
        fetch_ms = (time.time() - started) * 1000
        if resp.status_code != 200:
            print(f"Round {round_no}: HTTP {resp.status_code} {resp.text[:300]}")
            break
        data = resp.json()
        print(f"Round {round_no}: {data['Status']:<8} datastore={data['existing_count']}  "
              f"next_source={data['next_source']}  fetch round trip={fmt(fetch_ms)}", end="", flush=True)
        client_rows.append((round_no, bid, "client_fetch_round_trip", fetch_ms, ""))

        ai_ms, ai_titles = None, []
        if data["Status"] != "complete":
            ai_batches.add(bid)
            ai_ms, ai_titles = wait_for_ai_recipes(db, collection, bid, started, args.timeout)
            print(f"  AI recipes ready={fmt(ai_ms)} ({len(ai_titles)} recipes)" if ai_ms
                  else f"  AI recipes NOT ready after {args.timeout}s", end="")
            client_rows.append((round_no, bid, "client_ai_recipes_ready", ai_ms, f"{len(ai_titles)} recipes"))
        print()

        shown_ids += [r["recipe_id"] for r in data["results"]]
        shown_titles += [r["recipeTitle"] for r in data["results"]] + ai_titles
        next_source = data["next_source"]

    test_total_ms = (time.time() - test_start) * 1000

    # service-side step timings
    if args.local:
        server = server_timings_local(args.timing_file, set(batch_ids))
    else:
        server = server_timings_cloud(project, batch_ids, ai_batches)

    # ----- report -----
    rows = list(client_rows)
    for entry in server:
        bid = entry.get("request_id")
        round_no = batch_ids.index(bid) + 1 if bid in batch_ids else 0
        detail = ", ".join(f"{k}={v}" for k, v in entry.items()
                           if k not in ("request_id", "step", "duration_ms", "at", "message", "severity"))
        rows.append((round_no, bid, entry.get("step"), entry.get("duration_ms"), detail))

    print("\n" + "=" * 92)
    for round_no, bid in enumerate(batch_ids, start=1):
        print(f"\nROUND {round_no}  ({bid})")
        print(f"  {'Step':<26}{'Service':<10}{'Time':>10}   What")
        print("  " + "-" * 88)
        for _, b, step, ms, detail in [r for r in rows if r[1] == bid and r[2].startswith("client_")]:
            label = "frontend -> datastore response" if step == "client_fetch_round_trip" \
                else "frontend -> AI recipes in Firestore"
            print(f"  {step:<26}{'client':<10}{fmt(ms):>10}   {label} {('(' + detail + ')') if detail else ''}")
        steps = sorted([r for r in rows if r[1] == bid and not r[2].startswith("client_")],
                       key=lambda r: STEP_ORDER.get(r[2], 99))
        for _, b, step, ms, detail in steps:
            svc, desc = STEP_INFO.get(step, ("", ""))
            extra = f" [{detail}]" if detail else ""
            print(f"  {step:<26}{svc:<10}{fmt(ms):>10}   {desc}{extra}")
        if not steps:
            print("  (no service timings found for this round)")
    print("\n" + "=" * 92)
    print(f"WHOLE TEST ({len(batch_ids)} rounds, including waiting for every AI batch): {fmt(test_total_ms)}")

    os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
    out_path = os.path.join(ROOT, "tests", "results", f"timing_{request_id}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "batch_id", "step", "service", "duration_ms", "description", "details"])
        for round_no, bid, step, ms, detail in sorted(
                rows, key=lambda r: (r[0], r[2].startswith("client_") is False, STEP_ORDER.get(r[2], 99))):
            svc, desc = STEP_INFO.get(step, ("client", step.replace("client_", "").replace("_", " ")))
            writer.writerow([round_no, bid, step, svc, ms if ms is None else round(ms), desc, detail])
        writer.writerow([])
        writer.writerow(["all", request_id, "whole_test_total", "client", round(test_total_ms),
                         "whole test incl. waiting for AI batches", ""])
    print(f"Saved: {out_path}\n")


if __name__ == "__main__":
    sys.exit(main())