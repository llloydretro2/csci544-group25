"""E15: the frozen v1 (E13) and v2 (E14) measures on the new data (Kaggle omermetinn, 2015–2019, 5 companies).

Pre-specification: project/topic/2026-10-21-e15-prespec.md. No prompt is new: v1 = e13_day_run (hash 68e6378239b605f1),
v2's extra samples and STANCE = e14_run (hash 172f1d919fb472bb).

Parts, run in this order (each resumable, each in a random order so an early stop still covers all tickers / years):
  v1       every stock-day, tweet sample seed 0, E13's 10 calls                         → v1.jsonl
  v2       every stock-day with > 30 tweets, samples seed 2 and 3, E14's 7 calls each    → v2.jsonl
  stance   STANCE on the seed-0 sample of every stock-day                                → stance.jsonl
  nospam   2,000 random stock-days (seed 0): 30 tweets with < 5 cashtags, E13's 10 calls → nospam.jsonl

    python e15_run.py --build                                   # Mac: write e15_days.jsonl, print its hash
    python e15_run.py --host http://localhost:11434 --limit 20  # speed check: first 20 v1 stock-days
    python e15_run.py --host http://localhost:11434             # everything, resumable
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import e13_day_run as e13
import e14_run as e14
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data" / "processed_e15"
N_NOSPAM = 2000
PARTS = ["v1", "v2", "stance", "nospam"]


def out_dir():
    return HERE / "results" / f"2026-10-21-e15-{e13.MODEL.replace(':', '-')}"


def sample(g, seed):
    s = g.sample(e13.K, random_state=seed) if len(g) > e13.K else g
    return s.sort_values(["created_at", "text_model"]).text_model.tolist()


def build():
    t = pd.read_csv(DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep",
                                                       "many_cashtags"])
    t = t[t.keep]
    t["text_model"] = t.text_model.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    sd = pd.read_csv(DATA / "stock_day.csv")
    sd = sd[sd.n_keep >= e13.MIN_TWEETS]
    groups = {k: g for k, g in t.groupby(["ticker", "trading_day"])}
    keys = sorted(zip(sd.ticker, sd.trading_day))
    rng = np.random.default_rng(0)
    nospam = {keys[i] for i in rng.choice(len(keys), N_NOSPAM, replace=False)}
    recs = []
    for ticker, day in keys:
        g = groups[(ticker, day)]
        if len(g) != int(sd.loc[(sd.ticker == ticker) & (sd.trading_day == day), "n_keep"].iloc[0]):
            sys.exit(f"kept-tweet count mismatch for {ticker} {day}")
        base = {"ticker": ticker, "date": day, "n": len(g)}
        tw = sample(g, 0)
        recs.append({**base, "uid": f"{ticker}|{day}|v1", "part": "v1", "k": len(tw), "tweets": tw})
        if len(g) > e13.K:
            for seed, (jorder, porder) in [(2, e14.SEEDS[2]), (3, e14.SEEDS[3])]:
                tw = sample(g, seed)
                recs.append({**base, "uid": f"{ticker}|{day}|s{seed}", "part": "v2", "seed": seed, "k": len(tw),
                             "judge_order": jorder, "plain_order": porder, "tweets": tw})
        if (ticker, day) in nospam:
            gn = g[~g.many_cashtags]
            tw = sample(gn, 0)
            recs.append({**base, "n": len(gn), "uid": f"{ticker}|{day}|nospam", "part": "nospam", "k": len(tw),
                         "tweets": tw})
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "e15_days.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    counts = pd.Series([r["part"] for r in recs]).value_counts().to_dict()
    print(f"wrote {path}: {counts}; sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--part", choices=PARTS + ["all"], default="all")
    ap.add_argument("--limit", type=int, default=0, help="score at most this many records of the first part, then stop")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.build:
        return build()
    out = out_dir()
    path = out / "e15_days.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing: run --build on the Mac, then let OneDrive sync it")
    print(f"e15_days.jsonl sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; "
          f"v1 hash {e13.PROMPT_HASH}; v2 hash {e14.E14_HASH}", flush=True)
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    by_part = {p: [r for r in recs if r["part"] == p] for p in ("v1", "v2", "nospam")}
    by_part["stance"] = by_part["v1"]
    fns = {"v1": e13.score, "v2": e14.score_sample, "stance": e14.score_stance, "nospam": e13.score}
    llm = Ollama(args.host, e13.MODEL, num_ctx=e13.NUM_CTX, workers=args.workers)
    print("server models:", llm.ping(), flush=True)
    deadline = time.time() + args.minutes * 60
    for part in (PARTS if args.part == "all" else [args.part]):
        rs = [by_part[part][i] for i in np.random.default_rng(1).permutation(len(by_part[part]))]
        if args.limit:
            done = e13.done_uids(out / f"{part}.jsonl")
            rs = [r for r in rs if r["uid"] not in done][:args.limit]
        finished = e14.run(llm, rs, fns[part], out / f"{part}.jsonl", deadline, args.workers, part)
        if args.limit or not finished:
            break
    print(f"usage: {llm.usage}", flush=True)


if __name__ == "__main__":
    main()
