"""C2: full run for the main test (RQ2), stance-first, through an Ollama server (RTX 4070 Ti on the LAN).

Universe: kept tweets on the 856 stock-days with >= 10 kept tweets, up to 50 per stock-day (seed 0) —
about 24,400 tweets. Only ~1 in 5 tweets takes a stance, so the expensive arms run only where they matter:

  phase 1 (every tweet, 2 calls)     has_view; single call 0–100
  phase 2 (stance tweets, 7 calls)   3 investor personas (0–100 each); bull case; bear case;
                                     judge 0–100; judge again with the arguments swapped

Prompts come from pilot_v2.py, so numbers are comparable with the pilots. Tweets run round-robin across
stock-days (every day's 1st tweet, then every day's 2nd, ...), so a run stopped early still covers every
day evenly. Resumable: results go to phase1.jsonl / phase2.jsonl and finished tweets are skipped.

    python full_run.py --host http://192.168.x.x:11434 --model qwen2.5:7b-instruct-q8_0
    python full_run.py ... --phase 1          # stance + single only
    python full_run.py ... --minutes 300      # stop after 5 hours (resume later)
    python full_run.py ... --cap 0            # E11: all kept tweets; first run prepare_full_all.py to reuse scored ones

Output: results/2026-10-20-full-<model>/{tweets.csv,phase1.jsonl,phase2.jsonl}. Daily aggregation and the
regression live in ../analysis/full_run_analysis.py.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import pilot_v2 as v2
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data" / "processed"
CAP, MIN_TWEETS, SEED = 50, 10, 0
JUDGE_SWAPPED = ("Stock: {ticker}\nTweet: {text}\n\n"
                 "Argument that the author is BEARISH:\n{bear}\n\n"
                 "Argument that the author is BULLISH:\n{bull}\n\n"
                 "Weigh both arguments against the tweet itself. {question}")


def select(out, cap=CAP):
    t = pd.read_csv(DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep"])
    sd = pd.read_csv(DATA / "stock_day.csv")
    t = t[t.keep].merge(sd.loc[sd.n_keep >= MIN_TWEETS, ["ticker", "trading_day"]])
    if cap:
        t = t.groupby(["ticker", "trading_day"], group_keys=False).apply(lambda g: g.sample(min(len(g), cap), random_state=SEED))
    t = t.rename(columns={"text_model": "text"}).reset_index(drop=True)
    t["tid"] = range(len(t))
    t["k"] = t.groupby(["ticker", "trading_day"]).cumcount()
    t[["tid", "ticker", "trading_day", "k", "created_at", "text"]].to_csv(out / "tweets.csv", index=False)
    return t


def msg(prompt, system=v2.SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def ask(r, q):
    return v2.ASK.format(ticker=r.ticker, text=r.text, question=q.format(ticker=r.ticker))


def phase1(llm, r):
    return {"tid": int(r.tid), "view": llm.chat(msg(ask(r, v2.VIEW))), "single": llm.chat(msg(ask(r, v2.NUMBER)))}


def phase2(llm, r):
    rec = {"tid": int(r.tid)}
    for i, p in enumerate(v2.PERSONAS):
        rec[f"persona{i + 1}"] = llm.chat(msg(ask(r, v2.NUMBER), system=p))
    rec["bull"] = llm.chat(msg(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bullish")), max_tokens=160)
    rec["bear"] = llm.chat(msg(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bearish")), max_tokens=160)
    for key, tpl in [("debate", v2.JUDGE), ("debate_swap", JUDGE_SWAPPED)]:
        rec[key] = llm.chat(msg(tpl.format(ticker=r.ticker, text=r.text, bull=rec["bull"], bear=rec["bear"],
                                           question=v2.NUMBER.format(ticker=r.ticker))))
    return rec


def load(path):
    return {json.loads(l)["tid"]: json.loads(l) for l in path.read_text().splitlines()} if path.exists() else {}


def run(llm, rows, fn, path, label, deadline, workers):
    done = load(path)
    todo = [r for r in rows if int(r.tid) not in done]
    print(f"{label}: {len(rows)} tweets, {len(done)} done, {len(todo)} to go", flush=True)
    lock, t0, k = threading.Lock(), time.time(), 0
    with path.open("a") as f, ThreadPoolExecutor(workers) as ex:
        it = iter(todo)
        pending = {ex.submit(fn, llm, r) for r in [next(it) for _ in range(min(workers * 2, len(todo)))]}
        while pending:
            fut = next(as_completed(pending))
            pending.remove(fut)
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            k += 1
            if k % 200 == 0:
                el = time.time() - t0
                print(f"  {label} {len(done) + k}/{len(rows)}  {el / 60:.1f} min  ({el / k:.2f} s/tweet)", flush=True)
            if time.time() < deadline:
                nxt = next(it, None)
                if nxt is not None:
                    pending.add(ex.submit(fn, llm, nxt))
    finished = len(done) + k == len(rows)
    print(f"{label}: {'finished' if finished else 'stopped (time budget)'} after {(time.time() - t0) / 60:.1f} min", flush=True)
    return finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--phase", type=int, choices=[1, 2], default=None, help="run only this phase")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cap", type=int, default=CAP, help="max tweets per stock-day; 0 = all tweets (E11)")
    args = ap.parse_args()

    tag = args.model.replace(":", "-").replace("/", "-")
    name = f"2026-10-20-full-{tag}" if args.cap == CAP else f"2026-10-21-full-all-{tag}" if args.cap == 0 \
        else f"full-cap{args.cap}-{tag}"
    out = HERE / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    tw = pd.read_csv(out / "tweets.csv") if (out / "tweets.csv").exists() else select(out, args.cap)
    tw = tw.sort_values(["k", "ticker", "trading_day"])
    print(f"{len(tw)} tweets on {tw.groupby(['ticker', 'trading_day']).ngroups} stock-days", flush=True)

    llm = Ollama(args.host, args.model, workers=args.workers)
    print("server models:", llm.ping(), flush=True)
    deadline = time.time() + args.minutes * 60

    ok1 = True
    if args.phase in (None, 1):
        ok1 = run(llm, list(tw.itertuples()), phase1, out / "phase1.jsonl", "phase 1", deadline, args.workers)
    if args.phase in (None, 2) and (ok1 or args.phase == 2):
        p1 = load(out / "phase1.jsonl")
        stance = {tid for tid, rec in p1.items() if rec["view"].lower().startswith("yes")}
        rows = [r for r in tw.itertuples() if int(r.tid) in stance]
        print(f"stance tweets: {len(stance)} of {len(p1)} scored in phase 1 ({len(stance) / max(1, len(p1)):.0%})", flush=True)
        run(llm, rows, phase2, out / "phase2.jsonl", "phase 2", deadline, args.workers)
    u = llm.usage
    print(f"calls {u['calls']} | prompt tokens {u['prompt']} | completion tokens {u['completion']} | longest prompt {u['max_prompt']}")


if __name__ == "__main__":
    main()
