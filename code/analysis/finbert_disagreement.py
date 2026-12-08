"""Item 2b: does FinBERT-measured disagreement add to the held-out volatility baseline?

From results/finbert_scores.csv, per stock-day:

  D_prob   mean over tweets of d_i = 1 − |2c_i − 1|, with c_i = P(pos) / (P(pos) + P(neg))
           — the same per-tweet formula the LLM arms use, so the arms are directly comparable
  D_af     Antweiler & Frank (2004) disagreement on argmax labels: sqrt(1 − B²),
           B = (n_pos − n_neg) / (n_pos + n_neg); days with no positive or negative tweet get the train mean
  bull     mean c_i (a sentiment level, as a control: is it disagreement or just mood?)
  D_op     D_prob on opinionated tweets only (argmax label not neutral) — neutral tweets have c ≈ 0.5
           and so count as "maximally contested" in D_prob; days with no opinionated tweet get the train mean
  neu      share of tweets labelled neutral

Each is computed on all kept tweets and on ≤ 20 tweets per stock-day (seed 0), the budget the LLM
full run will use. Features are z-scored with train-set mean and sd before entering the regression.

    python finbert_disagreement.py      → results/finbert_disagreement.txt, results/stockday_finbert.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from panel import build_panel, evaluate, bootstrap_mse_gain

OUT = Path(__file__).resolve().parent / "results"
s = pd.read_csv(OUT / "finbert_scores.csv", parse_dates=["trading_day"])
s["c"] = s.p_positive / (s.p_positive + s.p_negative)
s["d"] = 1 - (2 * s.c - 1).abs()
s["lab"] = s[["p_positive", "p_negative", "p_neutral"]].values.argmax(1)   # 0 pos, 1 neg, 2 neu


def daily(df):
    g = df.groupby(["ticker", "trading_day"])
    npos, nneg = g.lab.apply(lambda x: (x == 0).sum()), g.lab.apply(lambda x: (x == 1).sum())
    B = (npos - nneg) / (npos + nneg).replace(0, np.nan)
    op = df[df.lab != 2].groupby(["ticker", "trading_day"]).d.mean()
    return pd.DataFrame({"D_prob": g.d.mean(), "D_af": np.sqrt(1 - B ** 2), "bull": g.c.mean(),
                         "D_op": op, "neu": g.lab.apply(lambda x: (x == 2).mean())}).reset_index()


sub20 = s.groupby(["ticker", "trading_day"], group_keys=False).apply(lambda g: g.sample(min(len(g), 20), random_state=0))
feats = daily(s).merge(daily(sub20), on=["ticker", "trading_day"], suffixes=("", "_20"))
feats.to_csv(OUT / "stockday_finbert.csv", index=False)

panel, cut = build_panel()
panel = panel.merge(feats.rename(columns={"trading_day": "day"}), on=["ticker", "day"], how="left")
tr = panel.text_ok & (panel.split == "train")
for c in ["D_prob", "D_af", "bull", "D_op", "neu", "D_prob_20", "D_af_20", "bull_20", "D_op_20", "neu_20"]:
    panel[c] = panel[c].fillna(panel.loc[tr, c].mean())
    panel[c] = (panel[c] - panel.loc[tr, c].mean()) / panel.loc[tr, c].std()

B1 = ["lvol", "lvix", "ln_n"]
B2 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n"]
L = [f"Text universe: {panel.text_ok.sum()} stock-days; train < {cut:%Y-%m-%d} ≤ test "
     f"({(panel.text_ok & (panel.split == 'test')).sum()} test stock-days).",
     "ΔMSE = MSE(baseline) − MSE(baseline + feature) on the test set; > 0 means the feature helps.",
     "95% interval from a day-block bootstrap of test days (2,000 draws). Coefficient is per 1 train-sd, day-clustered SE.", ""]
for bname, base in [("B1 (past vol + VIX + tweets)", B1), ("B2 (B1 + HAR weekly/monthly)", B2)]:
    b = evaluate(panel, base)
    L.append(f"{bname}: test R² {b['r2_test']:.3f}, MSE {b['mse_test']:.4f}")
    L.append(f"  {'+ feature':22s} {'coef':>7s} {'(se)':>7s} {'R² test':>8s} {'ΔMSE':>8s}  {'95% CI':>17s}  P(ΔMSE≤0)")
    for f in ["D_prob", "D_af", "D_op", "neu", "bull", "D_prob_20", "D_af_20", "D_op_20", ["D_op", "neu"]]:
        cols = base + (f if isinstance(f, list) else [f])
        m = evaluate(panel, cols)
        key = f[0] if isinstance(f, list) else f
        g, lo, hi, p0 = bootstrap_mse_gain(panel, base, cols)
        name = "+".join(f) if isinstance(f, list) else f
        L.append(f"  {name:22s} {m['beta'][key]:7.3f} ({m['se'][key]:5.3f}) {m['r2_test']:8.3f} {g:8.4f}  "
                 f"[{lo:7.4f}, {hi:7.4f}]  {p0:.2f}")
    L.append("")
corr = panel.loc[panel.text_ok, ["D_prob", "D_af", "D_op", "neu", "bull", "ln_n", "lvol"]].corr().round(2)
L += ["Correlations on the text universe:", corr.to_string()]
text = "\n".join(L)
(OUT / "finbert_disagreement.txt").write_text(text + "\n")
print(text)
