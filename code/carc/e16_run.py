"""E16: which part of the debate carries the information? (pre-specification: project/topic/2026-10-23-e16-prespec.md)

Measurement only — nothing here touches prices. Reuses E15's tweet samples AND E15's bull / bear arguments, so the
only thing that changes between variants is what the judge is shown:
  both       tweets + bull case + bear case        (already in E15: v1 bull-first record, v2 seed-2 record)
  bearonly   tweets + bear case only
  bullonly   tweets + bull case only
  argsonly   bull case + bear case, NO tweets
  plain      tweets only                           (already in E15)
Each new variant asks SPLIT and LEAN once, on two tweet samples per day (seed 0 and seed 2, both bull-first / oldest
first in E15), so test–retest can be computed per variant: 200 days × 2 samples × 3 variants × 2 questions = 2,400 calls.

Days (selected from E15's measures only, no outcome): the 40 H2c days (20 where E15 v2 debate and no-debate SPLIT
differ most, 20 random) + 160 random other days, all with > 30 tweets.

    python e16_run.py --build                         # Mac: select days, write e16_days.jsonl and the H2c day list
    python e16_run.py --host http://localhost:11434   # Windows: resumable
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
import pilot_v2 as v2
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
N_DIFFER, N_RANDOM, N_OTHER = 20, 20, 160
JUDGE_ONE = "{tweets}\n\n{case}\n\nCheck this case against the tweets themselves. {question}"
ARGS_ONLY = ("Stock: {ticker}\nTwo analysts read the same day of tweets about {ticker}. Each wrote the strongest case "
             "for one side.\n\n{first}\n\n{second}\n\n{question}")
VARIANTS = ["bearonly", "bullonly", "argsonly"]
E16_HASH = hashlib.sha256(json.dumps([e13.PROMPT_HASH, JUDGE_ONE, ARGS_ONLY, VARIANTS]).encode()).hexdigest()[:16]


def out_dir():
    return HERE / "results" / f"2026-10-23-e16-{e13.MODEL.replace(':', '-')}"


def build():
    src = e15.out_dir()
    jl = lambda p: [json.loads(l) for l in (src / p).read_text(encoding="utf-8").splitlines() if l.strip()]
    days = {r["uid"]: r for r in jl("e15_days.jsonl")}
    v1 = {r["uid"]: r for r in jl("v1.jsonl")}
    v2rec = {r["uid"]: r for r in jl("v2.jsonl")}
    s2 = {u: r for u, r in v2rec.items() if u.endswith("|s2")}
    pp = v2.parse_prob
    rows = []
    for uid, r in v1.items():
        tk, d, _ = uid.split("|")
        u2 = f"{tk}|{d}|s2"
        if u2 not in s2:
            continue                                   # <= 30 tweets: no second sample
        q2, q3 = s2[u2], v2rec[f"{tk}|{d}|s3"]
        # E15 v2: equal weight per sample; sample 0 = mean of its two orders
        dsplit = ((pp(r["debate_split_bullfirst"]) + pp(r["debate_split_bearfirst"])) / 2 + pp(q2["debate_split"]) + pp(q3["debate_split"])) / 3
        psplit = ((pp(r["plain_split_fwd"]) + pp(r["plain_split_rev"])) / 2 + pp(q2["plain_split"]) + pp(q3["plain_split"])) / 3
        rows.append({"ticker": tk, "date": d, "gap": abs(dsplit - psplit)})
    D = pd.DataFrame(rows)
    # selection uses E15 v2 measures only (no outcome)
    rng = np.random.default_rng(0)
    D["tie"] = rng.random(len(D))
    differ = D.sort_values(["gap", "tie"], ascending=False).head(N_DIFFER)
    rest = D.drop(differ.index)
    rand = rest.sample(N_RANDOM, random_state=0)
    other = rest.drop(rand.index).sample(N_OTHER, random_state=1)
    sel = pd.concat([differ.assign(stratum="h2c_differ"), rand.assign(stratum="h2c_random"),
                     other.assign(stratum="e16_only")])
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    sel[["ticker", "date", "stratum", "gap"]].to_csv(out / "selected_days.csv", index=False)
    recs = []
    for r in sel.itertuples():
        for seed, rec, tw in [(0, v1[f"{r.ticker}|{r.date}|v1"], days[f"{r.ticker}|{r.date}|v1"]),
                              (2, s2[f"{r.ticker}|{r.date}|s2"], days[f"{r.ticker}|{r.date}|s2"])]:
            recs.append({"uid": f"{r.ticker}|{r.date}|s{seed}", "ticker": r.ticker, "date": r.date, "seed": seed,
                         "stratum": r.stratum, "n": tw["n"], "k": tw["k"], "tweets": tw["tweets"],
                         "bull": rec["bull"], "bear": rec["bear"]})
    path = out / "e16_days.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {path}: {len(recs)} samples on {len(sel)} days {sel.stratum.value_counts().to_dict()}; "
          f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def score(llm, r):
    rec, usage = {"uid": r["uid"], "e16_hash": E16_HASH}, {}

    def call(key, prompt):
        text, p, c = llm.chat_usage(e13.msg(prompt), e13.NUM_TOKENS, fmt=e13.SCORE)
        rec[key], usage[key] = text, [p, c]

    tk, fwd = r["ticker"], e13.tweets_block(r, "fwd")
    bull, bear = e13.BULL_CASE.format(bull=r["bull"]), e13.BEAR_CASE.format(bear=r["bear"])
    for q, tpl in [("split", e13.SPLIT), ("lean", e13.LEAN)]:
        question = tpl.format(ticker=tk)
        call(f"bearonly_{q}", JUDGE_ONE.format(tweets=fwd, case=bear, question=question))
        call(f"bullonly_{q}", JUDGE_ONE.format(tweets=fwd, case=bull, question=question))
        call(f"argsonly_{q}", ARGS_ONLY.format(ticker=tk, first=bull, second=bear, question=question))
    rec["usage"] = usage
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.build:
        return build()
    out = out_dir()
    path = out / "e16_days.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing")
    print(f"e16_days.jsonl sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; E16 hash {E16_HASH}", flush=True)
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    recs = [recs[i] for i in np.random.default_rng(0).permutation(len(recs))]
    llm = Ollama(args.host, e13.MODEL, num_ctx=e13.NUM_CTX, workers=args.workers)
    print("server models:", llm.ping(), flush=True)
    e14.run(llm, recs, score, out / "e16.jsonl", time.time() + args.minutes * 60, args.workers, "E16 judge variants")
    print(f"usage: {llm.usage}", flush=True)


if __name__ == "__main__":
    main()
