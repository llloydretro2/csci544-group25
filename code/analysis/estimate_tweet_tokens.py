"""Estimate tokens per tweet for the tweet-level arms (E11), which did not log token counts (2026-11-18).

Calibration: the stock-day runs (E15 v1) logged Ollama's prompt and completion tokens per call. Rebuild those prompts
from the same templates and tweets, and fit tokens = a + b × characters (prompt) and tokens = b' × characters
(completion). Then rebuild every E11 tweet-level prompt and answer (all text is on disk) and convert.

    python estimate_tweet_tokens.py   → results/tweet_tokens_estimate.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import e13_day_run as e13  # noqa: E402
import pilot_v2 as v2  # noqa: E402
from full_run import JUDGE_SWAPPED  # noqa: E402

MODEL = "qwen2.5-14b-instruct-q4_K_M"
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
L = ["Tokens per tweet, tweet-level arms (E11) — ESTIMATED from characters, calibrated on logged E15 token counts", ""]

# ---------------- calibration on E15 v1 (bull / bear case calls: prompt and completion) ----------------
RUN15 = CARC / "results" / f"2026-10-21-e15-{MODEL}"
days = {d["uid"]: d for d in jl(RUN15 / "e15_days.jsonl")}
xs, ys, cx, cy = [], [], [], []
for q in jl(RUN15 / "v1.jsonl")[:1500]:
    d = days.get(q["uid"])
    if d is None or "usage" not in q:
        continue
    fwd = e13.tweets_block(d, "fwd")
    for side, SIDE, dirn in [("bull", "BULLISH", "up"), ("bear", "BEARISH", "down")]:
        p = e13.CASE.format(tweets=fwd, SIDE=SIDE, ticker=d["ticker"], dir=dirn)
        xs.append(len(e13.SYSTEM) + len(p)); ys.append(q["usage"][side][0])
        cx.append(len(q[side] or "")); cy.append(q["usage"][side][1])
xs, ys, cx, cy = map(np.array, (xs, ys, cx, cy))
b, a = np.polyfit(xs, ys, 1)
r = np.corrcoef(xs, ys)[0, 1]
bc = (cy.sum() / cx.sum())
L.append(f"calibration: prompt tokens = {a:.1f} + {b:.4f} × chars (r = {r:.3f}, {len(xs)} calls); "
         f"completion tokens = {bc:.4f} × chars")
ptok = lambda system, user: a + b * (len(system) + len(user))
ctok = lambda text: bc * len(text or "")

# ---------------- rebuild E11 tweet-level calls ----------------
RUN = CARC / "results" / f"2026-10-21-full-all-{MODEL}"
t = pd.read_csv(RUN / "tweets.csv").merge(pd.DataFrame(jl(RUN / "phase1.jsonl")), on="tid", how="left") \
      .merge(pd.DataFrame(jl(RUN / "phase2.jsonl")), on="tid", how="left")
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
ask = lambda r, q: v2.ASK.format(ticker=r.ticker, text=r.text, question=q.format(ticker=r.ticker))
rows = []
for r in t.itertuples():
    stance = ptok(v2.SYSTEM, ask(r, v2.VIEW)) + ctok(r.view)
    single = ptok(v2.SYSTEM, ask(r, v2.NUMBER)) + ctok(r.single)
    rec = {"has_view": r.has_view, "stance check": stance, "single call": single}
    if r.has_view and isinstance(r.bull, str):
        rec["3 personas"] = sum(ptok(p, ask(r, v2.NUMBER)) + ctok(getattr(r, f"persona{i + 1}"))
                                for i, p in enumerate(v2.PERSONAS))
        bull_p = v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bullish")
        bear_p = v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bearish")
        q = v2.NUMBER.format(ticker=r.ticker)
        j1 = v2.JUDGE.format(ticker=r.ticker, text=r.text, bull=r.bull, bear=r.bear, question=q)
        j2 = JUDGE_SWAPPED.format(ticker=r.ticker, text=r.text, bull=r.bull, bear=r.bear, question=q)
        rec["debate"] = (ptok(v2.SYSTEM, bull_p) + ctok(r.bull) + ptok(v2.SYSTEM, bear_p) + ctok(r.bear)
                         + ptok(v2.SYSTEM, j1) + ctok(r.debate) + ptok(v2.SYSTEM, j2) + ctok(r.debate_swap))
    rows.append(rec)
T = pd.DataFrame(rows)
S = T[T.has_view]
L += ["", f"E11: {len(T):,} tweets, {len(S):,} stance tweets. Mean estimated tokens (prompt + completion):",
      f"   {'arm':22s} {'calls per stance tweet':>22s} {'tokens per stance tweet':>24s} {'× single call':>14s}"]
base = S["single call"].mean()
for arm, calls in [("single call", 1), ("3 personas", 3), ("debate", 4)]:
    m = S[arm].mean()
    L.append(f"   {arm:22s} {calls:22d} {m:24.0f} {m / base:14.1f}")
L.append(f"   {'stance check (shared)':22s} {1:22d} {T['stance check'].mean():24.0f}   (every tweet, before any arm)")
L.append(f"   FinBERT: no LLM tokens (a 110M-parameter classifier run locally)")
tot = {a: S[a].sum() for a in ["single call", "3 personas", "debate"]}
L.append(f"   totals over all stance tweets: " + ", ".join(f"{k} {v / 1e6:.2f}M" for k, v in tot.items())
         + f"; stance checks {T['stance check'].sum() / 1e6:.2f}M")
out = HERE / "results" / "tweet_tokens_estimate.txt"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
