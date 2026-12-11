"""
Benchmark AI recipe generation: which Gemini model / region / mode is FASTEST and most
often returns ALL the recipes? Uses the real generation code (prompts, guardrails, duplicate
checks) from your laptop - no deploy needed. Each run costs a few Gemini calls.

Run from the project folder (itc_recipes), venv active:
    python tests/benchmark_ai.py
    python tests/benchmark_ai.py --runs 5 --configs "gemini-3.5-flash@global:parallel,gemini-2.5-flash@asia-south1:parallel"

A config is  model@location:mode   (mode = parallel or single)
Results are printed as a table and saved to tests/results/benchmark_<time>.csv
"""
import argparse
import csv
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LOG_LEVEL", "CRITICAL")          # keep the output readable
os.environ.setdefault("PROJECT_ID", "quiet-terminal-422106")

from shared import config                               # noqa: E402
from recipe_generate import generator                   # noqa: E402

DEFAULT_CONFIGS = ("gemini-3.5-flash@global:parallel,"
                   "gemini-3.5-flash@global:single,"
                   "gemini-2.5-flash@asia-south1:parallel,"
                   "gemini-2.5-flash@asia-south1:single")

# Ingredient lists from our tests (each asks for 5 recipes)
LISTS = [
    ["Mutton", "Onion", "Tomato", "Ginger", "Garlic"],
    ["Chicken", "Onion", "Tomato", "Yoghurt"],
    ["Carrot", "Chicken", "Green Bell Pepper"],
    ["Paneer", "Tomato", "Onion", "Capsicum"],
    ["Potato"],
    ["Garlic", "Green Onion", "Lemon", "Parsley"],
    ["Egg", "Onion", "Tomato"],
    ["Cabbage", "Cucumber", "Garlic", "Onion", "Potato", "Tomato", "Zucchini", "Parsley"],
]

# count every Gemini call: time and failures
CALLS = []
_real_call = generator._call_gemini


def _counting_call(*args, **kwargs):
    start = time.perf_counter()
    try:
        result = _real_call(*args, **kwargs)
        CALLS.append(("ok", time.perf_counter() - start, ""))
        return result
    except Exception as error:
        CALLS.append(("fail", time.perf_counter() - start, type(error).__name__ + ": " + str(error)[:80]))
        raise


generator._call_gemini = _counting_call


def run_config(spec, runs, count):
    model, rest = spec.split("@")
    location, mode = rest.split(":")
    config.GEMINI_MODEL, config.GEMINI_LOCATION, config.GENERATION_MODE = model, location, mode
    generator.reset_client()
    rows = []
    for k in range(runs):
        items = LISTS[k % len(LISTS)]
        CALLS.clear()
        start = time.perf_counter()
        error = ""
        try:
            recipes = generator.generate_recipes(f"bench-{k}", items, count, [])
        except Exception as exc:
            recipes, error = [], f"{type(exc).__name__}: {str(exc)[:80]}"
        seconds = time.perf_counter() - start
        failed = [c for c in CALLS if c[0] == "fail"]
        rows.append({"config": spec, "run": k + 1, "items": ", ".join(items), "recipes": len(recipes),
                     "seconds": round(seconds, 2), "gemini_calls": len(CALLS), "failed_calls": len(failed),
                     "slowest_call_s": round(max((c[1] for c in CALLS), default=0), 2),
                     "error": error or (failed[0][2] if failed else "")})
        print(f"  {spec:<40} run {k + 1}: {len(recipes)}/{count} recipes in {seconds:5.1f} s"
              f"  ({len(CALLS)} calls, {len(failed)} failed)")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Benchmark Gemini settings for AI recipe generation.")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS)
    parser.add_argument("--runs", type=int, default=6, help="runs per config (different ingredient lists)")
    parser.add_argument("--count", type=int, default=5, help="recipes asked for per run")
    args = parser.parse_args()

    all_rows, summary = [], []
    for spec in [s.strip() for s in args.configs.split(",") if s.strip()]:
        print(f"\n{spec}")
        rows = run_config(spec, args.runs, args.count)
        all_rows += rows
        times = [r["seconds"] for r in rows]
        full = sum(1 for r in rows if r["recipes"] >= args.count)
        summary.append((spec, statistics.median(times), sorted(times)[int(0.9 * (len(times) - 1))], max(times),
                        full, len(rows), sum(r["recipes"] for r in rows) / len(rows),
                        sum(r["failed_calls"] for r in rows), sum(r["gemini_calls"] for r in rows)))

    print("\n" + "=" * 110)
    print(f"{'config':<40}{'median':>8}{'p90':>8}{'max':>8}{'all 5 recipes':>16}{'avg recipes':>13}{'failed calls':>16}")
    for spec, med, p90, mx, full, n, avg, failed, calls in summary:
        print(f"{spec:<40}{med:7.1f}s{p90:7.1f}s{mx:7.1f}s{f'{full}/{n} runs':>16}{avg:13.1f}{f'{failed}/{calls}':>16}")
    print("=" * 110)
    print("Best = lowest median/p90 time AND all 5 recipes in every run.\n")

    os.makedirs(os.path.join(ROOT, "tests", "results"), exist_ok=True)
    path = os.path.join(ROOT, "tests", "results", f"benchmark_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved: {path}\n")


if __name__ == "__main__":
    main()