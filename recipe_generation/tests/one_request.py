"""
Send ONE request and show the full result: datastore recipes (Response 1) at once,
then the AI recipes (Response 2) when they are saved in Firestore, with the times.

Run from the project folder (itc_recipes), venv active:
    python tests/one_request.py --url https://itc-recipe-fetch-....run.app --items "Paneer,Tomato,Onion,Capsicum"
Local services:
    python tests/one_request.py --local --items "Paneer,Tomato,Onion,Capsicum"
"""
import argparse
import os
import re
import time
import uuid

import requests
from google.cloud import firestore

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_env_file(name):
    values = {}
    path = os.path.join(ROOT, "env", f"{name}.yaml")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r'^([A-Z_]+):\s*"?(.*?)"?\s*$', line)
                if m:
                    values[m.group(1)] = m.group(2)
    return values


def main():
    parser = argparse.ArgumentParser(description="Send one recipe request and show the result.")
    parser.add_argument("--url", help="itc-recipe-fetch URL (deployed)")
    parser.add_argument("--local", action="store_true", help="services running locally")
    parser.add_argument("--items", default="Paneer,Tomato,Onion,Capsicum")
    parser.add_argument("--id", default=None, help="request_id (default: a new one)")
    parser.add_argument("--timeout", type=int, default=90, help="max seconds to wait for AI recipes")
    args = parser.parse_args()
    if not args.url and not args.local:
        parser.error("give --url <fetch service URL> or --local")

    fetch_env, gen_env = read_env_file("fetch"), read_env_file("generate")
    url = args.url or "http://127.0.0.1:8080"
    request_id = args.id or "one-" + uuid.uuid4().hex[:8]
    items = [i.strip() for i in args.items.split(",") if i.strip()]
    body = {"request_id": request_id, "items": items}

    print(f"\nrequest_id: {request_id}\nitems:      {', '.join(items)}\ntarget:     {url}\n")

    # ---- Response 1: datastore recipes ----
    started = time.time()
    resp = requests.post(url, json=body, headers={"X-API-Key": fetch_env.get("API_KEY", "")}, timeout=60)
    fetch_s = time.time() - started
    if resp.status_code != 200:
        print(f"HTTP {resp.status_code}: {resp.text[:500]}")
        return
    r1 = resp.json()
    print(f"RESPONSE 1 (datastore)  -  {fetch_s:.2f} s")
    print(f"  Status={r1['Status']}  next_source={r1['next_source']}  "
          f"datastore={r1['existing_count']} of {r1['requested_count']}")
    for i, r in enumerate(r1["results"], 1):
        thumb = "thumbnail" if (r.get("thumbnail") or {}).get("url") else "no thumbnail"
        print(f"  {i}. {r['recipeTitle']}  (id {r['recipe_id']}, {thumb})")
    if not r1["results"]:
        print("  (no datastore recipe matched)")

    if r1["Status"] == "complete":
        print("\nAll recipes came from the datastore; no AI recipes needed.")
        return

    # ---- Response 2: AI recipes (wait for Firestore) ----
    missing = r1["requested_count"] - r1["existing_count"]
    print(f"\nWaiting for {missing} AI recipes", end="", flush=True)
    project = fetch_env.get("PROJECT_ID") or gen_env.get("PROJECT_ID")
    db = firestore.Client(project=project, database=gen_env.get("FIRESTORE_DATABASE", "webhookdb"))
    ref = db.collection(gen_env.get("GENERATED_COLLECTION", "generated_recipes")).document(request_id)
    doc = None
    while time.time() - started < args.timeout:
        snap = ref.get()
        if snap.exists:
            doc = snap.to_dict()
            break
        print(".", end="", flush=True)
        time.sleep(0.5)
    ai_s = time.time() - started
    print()
    if not doc:
        print(f"No AI recipes after {args.timeout} s. Check the itc-recipe-generate logs.")
        return

    print(f"\nRESPONSE 2 (AI)  -  ready {ai_s:.2f} s after the request")
    print(f"  generated={doc.get('generated_count')} of {missing}  total={doc.get('total_count')}  "
          f"webhook_status={doc.get('webhook_status')}")
    for i, r in enumerate(doc.get("results") or [], 1):
        print(f"\n  {i}. {r.get('Title')}  [{r.get('Diet')}, {r.get('Cooking Time')}, {r.get('Difficulty')}]")
        print(f"     {r.get('Description')}")
        print(f"     Ingredients: {', '.join(r.get('Ingredients') or [])}")
        print(f"     Steps: {len(r.get('Instructions to Cook') or [])}")

    print(f"\nTIMES:  datastore response {fetch_s:.2f} s  |  AI recipes ready {ai_s:.2f} s")
    print(f"Firestore: webhookdb > generated_recipes > {request_id}\n")


if __name__ == "__main__":
    main()