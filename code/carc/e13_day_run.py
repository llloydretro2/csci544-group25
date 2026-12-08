"""E13: stock-day level debate and its no-debate control, through an Ollama server (RTX 4070 Ti).

Pre-specification: project/topic/2026-10-20-e13-prespec.md (§2 sample, §3 prompts, §7 reliability, §9 procedure).

Each record is one stock-day: up to K = 30 of its kept tweets (seed 0 sample if more), in posting order.
  debate     bull case, bear case; judge × {SPLIT, LEAN} × {bull first, bear first}       6 calls
  plain      no arguments; {SPLIT, LEAN} × {tweets oldest first, newest first}            4 calls
Records: "main" = the 1,249 stock-days with >= 5 kept tweets; "resample" = 100 stock-days with > 30 tweets
(seed 1), shown a second sample of 30 tweets (seed 1) — the test–retest check in §7.

    python e13_day_run.py --build                                     # write days.jsonl (deterministic) + print its hash
    python e13_day_run.py --host http://localhost:11434 --pilot 20    # format pilot (§9 step 3) → pilot/<prompt hash>/
    python e13_day_run.py --host http://localhost:11434               # full run, resumable; --minutes to stop early

Output: results/2026-10-21-e13-day-<model>/{days.jsonl, results.jsonl, pilot/<prompt hash>/results.jsonl}.
Every result carries the hash of the prompts that produced it, so the analysis can refuse mixed prompt versions.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data" / "processed"
MODEL = "qwen2.5:14b-instruct-q4_K_M"
K, MIN_TWEETS, N_RESAMPLE, NUM_CTX = 30, 5, 100, 4096
ARG_TOKENS, NUM_TOKENS = 300, 16

# ---------------- prompts (§3; frozen after the format pilot) ----------------
SYSTEM = "You are a careful financial analyst. You read one day of tweets about one stock."
HEADER = ("Stock: {ticker}\nTweets about {ticker} posted after the previous market close and up to the close on "
          "{date} ({k} shown of {n}, {order}):")
ORDERS = {"fwd": "in posting order", "rev": "newest first"}
CASE = ("{tweets}\n\nYou are the {SIDE} analyst. In at most 120 words, make the strongest case that the authors of "
        "these tweets expect {ticker} to go {dir}. Cite tweets by number and use only what they say. If few or none "
        "of the tweets support this side, say so plainly instead of inventing reasons.")
JUDGE = "{tweets}\n\n{first}\n\n{second}\n\nCheck both cases against the tweets themselves. {question}"
BULL_CASE, BEAR_CASE = "Case that the authors are BULLISH:\n{bull}", "Case that the authors are BEARISH:\n{bear}"
PLAIN = "{tweets}\n\n{question}"
SPLIT = ("Judge the authors, not the stock: how divided are they about where {ticker} is heading? Answer with one "
         "integer from 0 to 100: 0 = they all lean the same way, or none of them takes a side; 100 = they are evenly "
         "split, with real support on both sides. Reply with only {{\"score\": <integer>}}.")
LEAN = ("On balance, do the authors lean bullish or bearish on {ticker}? Answer with one integer from 0 to 100: "
        "0 = clearly bearish, 50 = balanced or no lean, 100 = clearly bullish. Reply with only {{\"score\": <integer>}}.")
# Pilot 1 (hash ad1b424415dc70e5): with ~2,000-token prompts the model began with "Based on the analysis…" and hit
# the 8-token cap before any number (parse rate 0–30%). So the 0–100 answers are now constrained by Ollama to this
# JSON schema, and the cap is 16 tokens.
SCORE = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
PROMPT_HASH = hashlib.sha256(json.dumps(
    [SYSTEM, HEADER, ORDERS, CASE, JUDGE, BULL_CASE, BEAR_CASE, PLAIN, SPLIT, LEAN,
     K, NUM_CTX, ARG_TOKENS, NUM_TOKENS, SCORE]).encode()).hexdigest()[:16]
# Fields of one result record that hold a 0–100 answer.
NUMERIC = [f"debate_{q}_{o}" for q in ("split", "lean") for o in ("bullfirst", "bearfirst")] + \
          [f"plain_{q}_{o}" for q in ("split", "lean") for o in ("fwd", "rev")]


def run_dir(model):
    return HERE / "results" / f"2026-10-21-e13-day-{model.replace(':', '-').replace('/', '-')}"


# ---------------- inputs ----------------
def build(out):
    t = pd.read_csv(DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep"])
    sd = pd.read_csv(DATA / "stock_day.csv")
    t = t[t.keep].merge(sd.loc[sd.n_keep >= MIN_TWEETS, ["ticker", "trading_day", "n_keep"]])
    bad = t.groupby(["ticker", "trading_day"]).agg(n=("text_model", "size"), n_keep=("n_keep", "first"))
    if (bad.n != bad.n_keep).any():
        sys.exit("kept-tweet counts disagree with stock_day.csv; rebuild the processed data first")
    t["text_model"] = t.text_model.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    groups = {k: g for k, g in t.groupby(["ticker", "trading_day"])}
    rng = np.random.default_rng(1)
    big = sorted(k for k, g in groups.items() if len(g) > K)
    resample = {big[i] for i in rng.choice(len(big), N_RESAMPLE, replace=False)}
    recs = []
    for (ticker, day), g in sorted(groups.items()):
        for tag, seed in [("main", 0)] + ([("resample", 1)] if (ticker, day) in resample else []):
            s = g.sample(K, random_state=seed) if len(g) > K else g
            s = s.sort_values(["created_at", "text_model"])
            recs.append({"uid": f"{ticker}|{day}|{tag}", "set": tag, "ticker": ticker, "date": day,
                         "n": len(g), "k": len(s), "tweets": s.text_model.tolist()})
    out.mkdir(parents=True, exist_ok=True)
    path = out / "days.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    n_main = sum(r["set"] == "main" for r in recs)
    print(f"wrote {path}: {n_main} main stock-days, {len(recs) - n_main} resample; "
          f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def load_days(out):
    path = out / "days.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing: run with --build first (needs data/processed), or copy days.jsonl from the Mac")
    print(f"days.jsonl sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


# ---------------- prompts for one record ----------------
def tweets_block(r, order="fwd"):
    tw = r["tweets"] if order == "fwd" else r["tweets"][::-1]
    head = HEADER.format(ticker=r["ticker"], date=r["date"], k=r["k"], n=r["n"], order=ORDERS[order])
    return head + "\n" + "\n".join(f"[{i + 1}] {x}" for i, x in enumerate(tw))


def msg(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def score(llm, r):
    rec, usage = {"uid": r["uid"], "prompt_hash": PROMPT_HASH}, {}

    def call(key, prompt, max_tokens):
        text, p, c = llm.chat_usage(msg(prompt), max_tokens, fmt=SCORE if max_tokens == NUM_TOKENS else None)
        rec[key], usage[key] = text, [p, c]

    tk, fwd = r["ticker"], tweets_block(r, "fwd")
    call("bull", CASE.format(tweets=fwd, SIDE="BULLISH", ticker=tk, dir="up"), ARG_TOKENS)
    call("bear", CASE.format(tweets=fwd, SIDE="BEARISH", ticker=tk, dir="down"), ARG_TOKENS)
    bull, bear = BULL_CASE.format(bull=rec["bull"]), BEAR_CASE.format(bear=rec["bear"])
    for q, tpl in [("split", SPLIT), ("lean", LEAN)]:
        question = tpl.format(ticker=tk)
        call(f"debate_{q}_bullfirst", JUDGE.format(tweets=fwd, first=bull, second=bear, question=question), NUM_TOKENS)
        call(f"debate_{q}_bearfirst", JUDGE.format(tweets=fwd, first=bear, second=bull, question=question), NUM_TOKENS)
    for o in ("fwd", "rev"):
        block = tweets_block(r, o)
        for q, tpl in [("split", SPLIT), ("lean", LEAN)]:
            call(f"plain_{q}_{o}", PLAIN.format(tweets=block, question=tpl.format(ticker=tk)), NUM_TOKENS)
    rec["usage"] = usage
    return rec


# ---------------- run ----------------
def done_uids(path):
    if not path.exists():
        return set()
    return {json.loads(l)["uid"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def run(llm, recs, path, deadline, workers):
    done = done_uids(path)
    todo = [r for r in recs if r["uid"] not in done]
    print(f"{len(recs)} records, {len(done)} done, {len(todo)} to go (prompt hash {PROMPT_HASH})", flush=True)
    lock, t0, k = threading.Lock(), time.time(), 0
    with path.open("a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(workers) as ex:
        it = iter(todo)
        pending = {ex.submit(score, llm, r) for r in [next(it) for _ in range(min(workers * 2, len(todo)))]}
        while pending:
            fut = next(as_completed(pending))
            pending.remove(fut)
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            k += 1
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {len(done) + k}/{len(recs)}  {el / 60:.1f} min  ({el / k:.1f} s/stock-day)", flush=True)
            if time.time() < deadline:
                nxt = next(it, None)
                if nxt is not None:
                    pending.add(ex.submit(score, llm, nxt))
    finished = len(done) + k == len(recs)
    print(f"{'finished' if finished else 'stopped (time budget)'} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="write days.jsonl and exit")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--pilot", type=int, default=0, help="format pilot on N random main stock-days (seed 0)")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    out = run_dir(args.model)
    if args.build:
        return build(out)
    recs = load_days(out)
    if args.pilot:
        main_recs = [r for r in recs if r["set"] == "main"]
        pick = np.random.default_rng(0).choice(len(main_recs), args.pilot, replace=False)
        recs, path = [main_recs[i] for i in sorted(pick)], out / "pilot" / PROMPT_HASH / "results.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        order = np.random.default_rng(0).permutation(len(recs))      # an early stop still covers all tickers/dates
        recs = sorted([recs[i] for i in order], key=lambda r: r["set"] != "main")
        path = out / "results.jsonl"
    llm = Ollama(args.host, args.model, num_ctx=NUM_CTX, workers=args.workers)
    print("server models:", llm.ping(), flush=True)
    run(llm, recs, path, time.time() + args.minutes * 60, args.workers)
    u = llm.usage
    print(f"calls {u['calls']} | prompt tokens {u['prompt']} | completion tokens {u['completion']} | "
          f"longest prompt {u['max_prompt']}")


if __name__ == "__main__":
    main()
