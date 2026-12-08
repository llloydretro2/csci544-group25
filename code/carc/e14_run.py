"""E14: second-version measurement (v2) — extra tweet samples, the STANCE question, a 7B comparison.

Pre-specification: project/topic/2026-10-21-e14-prespec.md. Measurement only: nothing here touches prices.

Evaluation days = E13's 100 "resample" stock-days (> 30 kept tweets). They already have full v1 records for the
tweet samples seed 0 (main) and seed 1 (resample). This adds, on the same days:
  samples   seeds 2–5, 30 tweets each; 7 calls per sample with the frozen v1 templates:
            bull, bear, judge SPLIT + LEAN in ONE argument order, plain SPLIT + LEAN in ONE tweet order, STANCE
            (seeds 2, 4: bull first, oldest first; seeds 3, 5: bear first, newest first)
  stance    STANCE for the seed 0 and seed 1 tweet samples (1 call each)
  7b        the full v1 record (10 calls) for seed 0 and seed 1, with qwen2.5:7b-instruct-q8_0

    python e14_run.py --build                      # write e14_days.jsonl (needs data/processed) + print its hash
    python e14_run.py --host http://localhost:11434            # all parts, resumable
    python e14_run.py --host ... --part samples|stance|7b

Output: results/2026-10-21-e14-<14B tag>/{e14_days.jsonl, samples.jsonl, stance.jsonl, v1_7b.jsonl}
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

import e13_day_run as e13
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
MODEL_7B = "qwen2.5:7b-instruct-q8_0"
SEEDS = {2: ("bullfirst", "fwd"), 3: ("bearfirst", "rev"), 4: ("bullfirst", "fwd"), 5: ("bearfirst", "rev")}
STANCE = ("What share of these tweets state or clearly imply a view on whether {ticker} will go up or go down? Answer "
          "with one integer from 0 to 100 (the percentage of the tweets shown). Reply with only {{\"score\": <integer>}}.")
E14_HASH = hashlib.sha256(json.dumps([e13.PROMPT_HASH, STANCE, sorted(SEEDS.items())]).encode()).hexdigest()[:16]


def out_dir():
    return HERE / "results" / f"2026-10-21-e14-{e13.MODEL.replace(':', '-')}"


def build():
    v1 = [json.loads(l) for l in (e13.run_dir(e13.MODEL) / "days.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_days = sorted({(r["ticker"], r["date"]) for r in v1 if r["set"] == "resample"})
    t = pd.read_csv(e13.DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep"])
    t = t[t.keep]
    t["text_model"] = t.text_model.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    groups = {k: g for k, g in t.groupby(["ticker", "trading_day"])}
    recs = []
    for ticker, day in eval_days:
        g = groups[(ticker, day)]
        assert len(g) > e13.K
        for seed, (jorder, porder) in SEEDS.items():
            s = g.sample(e13.K, random_state=seed).sort_values(["created_at", "text_model"])
            recs.append({"uid": f"{ticker}|{day}|s{seed}", "kind": "sample", "seed": seed, "ticker": ticker,
                         "date": day, "n": len(g), "k": e13.K, "judge_order": jorder, "plain_order": porder,
                         "tweets": s.text_model.tolist()})
    # sanity: re-drawing seeds 0 and 1 the same way must reproduce E13's tweet samples
    by_uid = {r["uid"]: r for r in v1}
    for ticker, day in eval_days[:5]:
        g = groups[(ticker, day)]
        for seed, tag in [(0, "main"), (1, "resample")]:
            s = g.sample(e13.K, random_state=seed).sort_values(["created_at", "text_model"])
            if s.text_model.tolist() != by_uid[f"{ticker}|{day}|{tag}"]["tweets"]:
                sys.exit(f"cannot reproduce E13's seed-{seed} sample for {ticker} {day}; check the processed data")
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "e14_days.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path}: {len(recs)} samples on {len(eval_days)} evaluation days; "
          f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def score_sample(llm, r):
    rec, usage = {"uid": r["uid"], "e14_hash": E14_HASH}, {}

    def call(key, prompt, max_tokens):
        text, p, c = llm.chat_usage(e13.msg(prompt), max_tokens, fmt=e13.SCORE if max_tokens == e13.NUM_TOKENS else None)
        rec[key], usage[key] = text, [p, c]

    tk, fwd = r["ticker"], e13.tweets_block(r, "fwd")
    call("bull", e13.CASE.format(tweets=fwd, SIDE="BULLISH", ticker=tk, dir="up"), e13.ARG_TOKENS)
    call("bear", e13.CASE.format(tweets=fwd, SIDE="BEARISH", ticker=tk, dir="down"), e13.ARG_TOKENS)
    bull, bear = e13.BULL_CASE.format(bull=rec["bull"]), e13.BEAR_CASE.format(bear=rec["bear"])
    first, second = (bull, bear) if r["judge_order"] == "bullfirst" else (bear, bull)
    plain = e13.tweets_block(r, r["plain_order"])
    for q, tpl in [("split", e13.SPLIT), ("lean", e13.LEAN)]:
        question = tpl.format(ticker=tk)
        call(f"debate_{q}", e13.JUDGE.format(tweets=fwd, first=first, second=second, question=question), e13.NUM_TOKENS)
        call(f"plain_{q}", e13.PLAIN.format(tweets=plain, question=question), e13.NUM_TOKENS)
    call("stance", e13.PLAIN.format(tweets=fwd, question=STANCE.format(ticker=tk)), e13.NUM_TOKENS)
    rec["usage"] = usage
    return rec


def score_stance(llm, r):
    text, p, c = llm.chat_usage(e13.msg(e13.PLAIN.format(tweets=e13.tweets_block(r, "fwd"),
                                                         question=STANCE.format(ticker=r["ticker"]))),
                                e13.NUM_TOKENS, fmt=e13.SCORE)
    return {"uid": r["uid"], "e14_hash": E14_HASH, "stance": text, "usage": {"stance": [p, c]}}


def run(llm, recs, fn, path, deadline, workers, label):
    """e13_day_run.run with another scoring function (same resumable loop)."""
    saved, e13.score = e13.score, fn
    try:
        print(f"== {label}", flush=True)
        return e13.run(llm, recs, path, deadline, workers)
    finally:
        e13.score = saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--part", choices=["samples", "stance", "7b", "all"], default="all")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.build:
        return build()
    out = out_dir()
    path = out / "e14_days.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing: run --build on the Mac, then let OneDrive sync it")
    print(f"e14_days.jsonl sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; E14 hash {E14_HASH}", flush=True)
    samples = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    v1 = [r for r in e13.load_days(e13.run_dir(e13.MODEL)) if r["set"] in ("main", "resample")]
    days = {(r["ticker"], r["date"]) for r in samples}
    v1_eval = [r for r in v1 if (r["ticker"], r["date"]) in days]
    deadline = time.time() + args.minutes * 60
    if args.part in ("samples", "stance", "all"):
        llm = Ollama(args.host, e13.MODEL, num_ctx=e13.NUM_CTX, workers=args.workers)
        print("server models:", llm.ping(), flush=True)
        if args.part in ("samples", "all"):
            run(llm, samples, score_sample, out / "samples.jsonl", deadline, args.workers, "samples (14B)")
        if args.part in ("stance", "all"):
            run(llm, v1_eval, score_stance, out / "stance.jsonl", deadline, args.workers, "STANCE for seeds 0, 1 (14B)")
        print(f"14B usage: {llm.usage}", flush=True)
    if args.part in ("7b", "all"):
        llm7 = Ollama(args.host, MODEL_7B, num_ctx=e13.NUM_CTX, workers=args.workers)
        run(llm7, v1_eval, e13.score, out / "v1_7b.jsonl", deadline, args.workers, "v1 prompts, 7B")
        print(f"7B usage: {llm7.usage}", flush=True)


if __name__ == "__main__":
    main()
