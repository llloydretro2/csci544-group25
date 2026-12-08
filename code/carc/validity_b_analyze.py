"""Analyse validity test B (see validity_b_extremes.py). Runs on partial results too.

Per stock-day, from the tweets scored so far:
  D_debate, D_single            mean d over all 8 tweets
  D_debate_avg                  d of the judge's c averaged over both argument orders (position bias removed)
  D_debate_view, D_single_view  mean d over tweets the model says take a view (NaN if none)
  view_share                    share of tweets with a view
plus FinBERT's daily D_prob and D_op on all of that day's tweets (../analysis/results/stockday_finbert.csv).

For each measure: high-surprise vs low-surprise days (Mann–Whitney U, two-sided; rank-biserial r,
positive = higher on high-surprise days), and Spearman with the residual over all 60 days.
Disagreement-predicts-volatility says: higher on high-surprise days, positive correlation.

    python validity_b_analyze.py   → results/2026-10-19-validity-b-extremes/summary.txt
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

import pilot_v2 as v2

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "2026-10-19-validity-b-extremes"
sel = pd.read_csv(OUT / "selection.csv")
tw = pd.read_csv(OUT / "tweets.csv")
raw = pd.DataFrame([json.loads(l) for l in (OUT / "raw.jsonl").read_text().splitlines()])
tw = tw.merge(raw, on="tid")
tw["has_view"] = tw.view.str.lower().str.startswith("yes")
for arm in ["single", "debate"]:
    tw[f"c_{arm}"] = tw[arm].map(v2.parse_prob)
    tw[f"d_{arm}"] = tw[f"c_{arm}"].map(v2.disagreement)
tw["c_debate_avg"] = (tw.c_debate + tw.debate_swap.map(v2.parse_prob)) / 2
tw["d_debate_avg"] = tw.c_debate_avg.map(v2.disagreement)
tw.drop(columns=["bull", "bear"]).to_csv(OUT / "scored.csv", index=False)

key = ["ticker", "trading_day"]
g = tw.groupby(key)
day = pd.DataFrame({"n_scored": g.size(), "view_share": g.has_view.mean(),
                    "D_debate": g.d_debate.mean(), "D_debate_avg": g.d_debate_avg.mean(),
                    "D_single": g.d_single.mean()})
v = tw[tw.has_view].groupby(key)
day["D_debate_view"] = v.d_debate.mean()
day["D_debate_avg_view"] = v.d_debate_avg.mean()
day["D_single_view"] = v.d_single.mean()
day = day.reset_index().merge(sel, on=key)
fb = pd.read_csv(HERE.parent / "analysis" / "results" / "stockday_finbert.csv")[key + ["D_prob", "D_op"]]
day = day.merge(fb.rename(columns={"D_prob": "FinBERT_D_prob", "D_op": "FinBERT_D_op"}), on=key, how="left")
day.to_csv(OUT / "stockday.csv", index=False)

L = [f"{len(tw)} of 480 tweets scored, {len(day)} of 60 stock-days "
     f"({(day.group == 'high').sum()} high, {(day.group == 'low').sum()} low); "
     f"model says the tweet takes a view: {tw.has_view.mean():.0%}", "",
     f"{'measure':16s} {'mean high':>9s} {'mean low':>9s} {'r_rb':>6s} {'p (MWU)':>8s}   {'ρ vs resid':>10s} {'p':>6s}  n"]
for m in ["D_debate", "D_debate_avg", "D_debate_view", "D_debate_avg_view", "D_single", "D_single_view", "FinBERT_D_prob", "FinBERT_D_op", "view_share"]:
    d = day.dropna(subset=[m])
    h, lo = d.loc[d.group == "high", m], d.loc[d.group == "low", m]
    if len(h) < 3 or len(lo) < 3:
        continue
    u, p = mannwhitneyu(h, lo, alternative="two-sided")
    r_rb = 2 * u / (len(h) * len(lo)) - 1
    rho, pr = spearmanr(d[m], d.resid)
    L.append(f"{m:16s} {h.mean():9.3f} {lo.mean():9.3f} {r_rb:6.2f} {p:8.3f}   {rho:10.2f} {pr:6.3f}  {len(d)}")
L += ["", "r_rb = rank-biserial correlation: +1 means every high-surprise day scores above every low-surprise day.",
      "With 30 vs 30, only fairly large effects (|r_rb| ≳ 0.3) reach p < .05; a null here does not rule out a small effect."]
text = "\n".join(L)
(OUT / "summary.txt").write_text(text + "\n")
print(text)
