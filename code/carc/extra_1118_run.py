"""Extra runs for the final presentation (2026-11-18), EXPLORATORY: requested after the pre-registered tests.

No prompt is new. Two parts, each resumable:

  tweets   items 2 + 3 of the Nov 18 reply to Mario: the tweet-level arms on the 1,200 tweets the H2c raters read
           (40 Top Companies stock-days × the 30 tweets of E15's seed-0 sample), so their daily Antweiler–Frank
           disagreement can be compared with the 3 human raters, next to the debate / no-debate day-level numbers.
             phase 1, every tweet:   stance check (VIEW) + single call (NUMBER)                 = E11 phase 1
             phase 2, stance tweets: 3 personas + bull + bear + judge × 2 orders                = E11 phase 2
                                     + 3 independent samples of NUMBER at temperature 1.0, seeds 1–3
                                       (the "vote3" arm of pilot_debate.py)
           Same templates (pilot_v2.py), model, num_ctx 2048 and greedy decoding as E11.

  samples  item 4: Top Companies 3-vs-3 test–retest. On E16's 200 days (all > 30 tweets) draw three NEW 30-tweet
           samples (seeds 4, 5, 6; E15 used 0, 2, 3) and score each with E14/E15 v2's 7 calls (hash 172f1d919fb472bb).
           Orders alternate as in E14: seeds 4, 6 bull first / oldest first; seed 5 bear first / newest first.
           Analysis: mean of samples {0, 2, 3} against mean of {4, 5, 6}.

    python extra_1118_run.py --build                              # Mac: needs data/processed_e15 (~2 GB CSV)
    python extra_1118_run.py --host http://localhost:11434        # Windows: tweets, then samples
    python extra_1118_run.py --host ... --part tweets|samples     # one part only; --minutes to stop early

Output: results/2026-11-18-extra-<model>/{tweets.csv, samples_days.jsonl, phase1.jsonl, phase2.jsonl, samples.jsonl}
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
import e15_run as e15
import e16_run as e16
import full_run as fr
import pilot_v2 as v2
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
H2C_KEY = HERE.parents[1] / "annotation" / "2026-10-23-h2c-40" / "key.csv"
NEW_SEEDS = {4: ("bullfirst", "fwd"), 5: ("bearfirst", "rev"), 6: ("bullfirst", "fwd")}
VOTE_T, VOTE_SEEDS = 1.0, (1, 2, 3)
EXTRA_HASH = hashlib.sha256(json.dumps([v2.SYSTEM, v2.VIEW, v2.NUMBER, v2.PERSONAS, v2.ASK, v2.ASK_CASE, v2.JUDGE,
                                        fr.JUDGE_SWAPPED, VOTE_T, VOTE_SEEDS, e14.E14_HASH,
                                        sorted(NEW_SEEDS.items())]).encode()).hexdigest()[:16]


def out_dir():
    return HERE / "results" / f"2026-11-18-extra-{e13.MODEL.replace(':', '-')}"


def jl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------- build (Mac) ----------------
def build():
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    days15 = {r["uid"]: r for r in jl(e15.out_dir() / "e15_days.jsonl")}

    # tweets: the 30 tweets each H2c rater read (E15 seed-0 sample, posting order)
    key = pd.read_csv(H2C_KEY)
    rows = []
    for r in key.itertuples():
        d = days15[f"{r.ticker}|{r.date}|v1"]
        for k, text in enumerate(d["tweets"]):
            rows.append({"day_no": r.day_no, "ticker": r.ticker, "trading_day": r.date, "k": k, "text": text})
    tw = pd.DataFrame(rows)
    tw.insert(0, "tid", range(len(tw)))
    tw.to_csv(out / "tweets.csv", index=False)
    print(f"tweets.csv: {len(tw)} tweets on {tw.day_no.nunique()} H2c days")

    # samples: three new 30-tweet samples on E16's 200 days
    sel = pd.read_csv(e16.out_dir() / "selected_days.csv")
    want = set(zip(sel.ticker, sel.date))
    parts = []
    for ch in pd.read_csv(e15.DATA / "tweets_clean.csv", chunksize=500_000,
                          usecols=["ticker", "trading_day", "created_at", "text_model", "keep"]):
        ch = ch[ch.keep]
        parts.append(ch[[(a, b) in want for a, b in zip(ch.ticker, ch.trading_day)]])
    t = pd.concat(parts)
    t["text_model"] = t.text_model.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    groups = {k: g for k, g in t.groupby(["ticker", "trading_day"])}
    for ticker, day in sorted(want)[:10]:          # the same draw must reproduce E15's seed-0 and seed-2 samples
        for seed, tag in [(0, "v1"), (2, "s2")]:
            if e15.sample(groups[(ticker, day)], seed) != days15[f"{ticker}|{day}|{tag}"]["tweets"]:
                sys.exit(f"cannot reproduce E15's seed-{seed} sample for {ticker} {day}; check data/processed_e15")
    recs = []
    for r in sel.itertuples():
        g = groups[(r.ticker, r.date)]
        assert len(g) > e13.K
        for seed, (jorder, porder) in NEW_SEEDS.items():
            tws = e15.sample(g, seed)
            recs.append({"uid": f"{r.ticker}|{r.date}|s{seed}", "ticker": r.ticker, "date": r.date, "seed": seed,
                         "stratum": r.stratum, "n": len(g), "k": len(tws), "judge_order": jorder,
                         "plain_order": porder, "tweets": tws})
    path = out / "samples_days.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"samples_days.jsonl: {len(recs)} samples on {len(sel)} days; "
          f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; extra hash {EXTRA_HASH}")


# ---------------- scoring (Windows) ----------------
def phase2_vote(llm, r):
    rec = fr.phase2(llm, r)
    for s in VOTE_SEEDS:
        rec[f"vote{s}"] = llm.chat_usage(fr.msg(fr.ask(r, v2.NUMBER)), 8, temperature=VOTE_T, seed=s)[0]
    rec["extra_hash"] = EXTRA_HASH
    return rec


def run_tweets(args, out, deadline):
    tw = pd.read_csv(out / "tweets.csv").sort_values(["k", "day_no"])     # round-robin over days
    rows = list(tw.itertuples())
    llm = Ollama(args.host, e13.MODEL, workers=args.tweet_workers)       # num_ctx 2048, as in E11
    print("server models:", llm.ping(), flush=True)
    if not fr.run(llm, rows, fr.phase1, out / "phase1.jsonl", "phase 1", deadline, args.tweet_workers):
        return False
    p1 = fr.load(out / "phase1.jsonl")
    stance = {tid for tid, rec in p1.items() if rec["view"].lower().startswith("yes")}
    print(f"stance tweets: {len(stance)} of {len(p1)} ({len(stance) / len(p1):.0%})", flush=True)
    ok = fr.run(llm, [r for r in rows if int(r.tid) in stance], phase2_vote, out / "phase2.jsonl", "phase 2",
                deadline, args.tweet_workers)
    print(f"tweets usage: {llm.usage}", flush=True)
    return ok


def run_samples(args, out, deadline):
    recs = jl(out / "samples_days.jsonl")
    recs = [recs[i] for i in np.random.default_rng(0).permutation(len(recs))]
    llm = Ollama(args.host, e13.MODEL, num_ctx=e13.NUM_CTX, workers=args.workers)
    print("server models:", llm.ping(), flush=True)
    ok = e14.run(llm, recs, e14.score_sample, out / "samples.jsonl", deadline, args.workers, "3 new samples (v2 calls)")
    print(f"samples usage: {llm.usage}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--part", choices=["tweets", "samples", "all"], default="all")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=2, help="stock-day part (as E14–E16)")
    ap.add_argument("--tweet-workers", type=int, default=4, help="tweet part (as E11)")
    args = ap.parse_args()
    if args.build:
        return build()
    out = out_dir()
    for f in ("tweets.csv", "samples_days.jsonl"):
        if not (out / f).exists():
            sys.exit(f"{out / f} missing: run --build on the Mac, then let OneDrive sync it")
    print(f"extra hash {EXTRA_HASH}; samples_days.jsonl sha256 "
          f"{hashlib.sha256((out / 'samples_days.jsonl').read_bytes()).hexdigest()}", flush=True)
    deadline, t0 = time.time() + args.minutes * 60, time.time()
    ok = True
    if args.part in ("tweets", "all"):
        ok = run_tweets(args, out, deadline)
    if args.part in ("samples", "all") and (ok or args.part == "samples"):
        run_samples(args, out, deadline)
    print(f"total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
