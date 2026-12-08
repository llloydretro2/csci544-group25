"""E11 setup: build the all-tweets run folder and carry over everything the capped run already scored.

The first full run (cap 50 per stock-day) scored 24,421 tweets. E11 uses every kept tweet on the 856 stock-days
(~49,900). This script writes results/2026-10-21-full-all-<model>/tweets.csv for the full set and copies the
existing phase-1 / phase-2 records across (matched on ticker, trading day, timestamp and text), so
`full_run.py --cap 0` only scores the ~25,500 new tweets.

    python prepare_full_all.py qwen2.5-14b-instruct-q4_K_M
"""
import json
import sys
from pathlib import Path

import pandas as pd

import full_run as fr

HERE = Path(__file__).resolve().parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct-q4_K_M"
OLD = HERE / "results" / f"2026-10-20-full-{TAG}"
NEW = HERE / "results" / f"2026-10-21-full-all-{TAG}"
NEW.mkdir(parents=True, exist_ok=True)
if (NEW / "phase1.jsonl").exists() or (NEW / "phase2.jsonl").exists():
    sys.exit(f"{NEW} already has results; not overwriting.")

new = fr.select(NEW, cap=0)                      # writes NEW/tweets.csv
old = pd.read_csv(OLD / "tweets.csv")
key = ["ticker", "trading_day", "created_at", "text"]
dup_new, dup_old = new.duplicated(key).sum(), old.duplicated(key).sum()
m = old[["tid"] + key].merge(new[["tid"] + key], on=key, suffixes=("_old", "_new"), how="left")
if m.tid_new.isna().any():
    sys.exit(f"{m.tid_new.isna().sum()} old tweets not found in the new selection; aborting.")
old2new = dict(zip(m.tid_old, m.tid_new.astype(int)))

n = {}
for phase in ("phase1", "phase2"):
    with (OLD / f"{phase}.jsonl").open() as fin, (NEW / f"{phase}.jsonl").open("w") as fout:
        k = 0
        for line in fin:
            rec = json.loads(line)
            rec["tid"] = old2new[rec["tid"]]
            fout.write(json.dumps(rec) + "\n")
            k += 1
    n[phase] = k
print(f"new selection: {len(new)} tweets on {new.groupby(['ticker', 'trading_day']).ngroups} stock-days "
      f"(duplicate keys: new {dup_new}, old {dup_old})")
print(f"carried over: phase1 {n['phase1']}, phase2 {n['phase2']}; still to score in phase 1: {len(new) - n['phase1']}")
