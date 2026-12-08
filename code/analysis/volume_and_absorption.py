"""Two follow-ups to the C3 null result (no model, only the saved full-run features).

1. Volume as the target. Antweiler & Frank (2004) found disagreement relates most clearly to trading volume.
   y = next-day log volume. Baseline V = ticker FE + today's log volume + its 5- and 22-day means
   + today's log volatility + log VIX + log(1 + tweets). Same held-out split and statistics as panel.py.
2. Is the information already in today's market? Spearman correlation (text universe) of each daily
   disagreement feature with today's volatility, today's volume and tweet count. If disagreement mostly tracks
   what the market already shows today, it can't add much for tomorrow.

    python volume_and_absorption.py   → results/volume_and_absorption.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from panel import DATA, TICKERS, build_panel, evaluate, bootstrap_mse_gain

OUT = Path(__file__).resolve().parent / "results"
MODELS = {"14B": "qwen2.5-14b-instruct-q4_K_M", "7B": "qwen2.5-7b-instruct-q8_0"}
FEATS = ["D_debate", "D_single", "D_persona", "P_spread", "AF_debate", "AF_single", "view_share"]

pr = pd.read_csv(DATA / "prices.csv", parse_dates=["Date"])
pr = pr[pr.ticker.isin(TICKERS)].sort_values(["ticker", "Date"]).copy()
pr["lv"] = np.log(pr.Volume.clip(lower=1))
g = pr.groupby("ticker").lv
pr["y_volume"] = g.shift(-1)
pr["lv_w"] = g.transform(lambda s: s.rolling(5).mean())
pr["lv_m"] = g.transform(lambda s: s.rolling(22).mean())
vol = pr.rename(columns={"Date": "day"})[["ticker", "day", "lv", "lv_w", "lv_m", "y_volume"]]

base_panel, cut = build_panel()
base_panel = base_panel.merge(vol, on=["ticker", "day"], how="left")
fb = pd.read_csv(OUT / "stockday_finbert.csv", parse_dates=["trading_day"])[["ticker", "trading_day", "D_op"]]
base_panel = base_panel.merge(fb.rename(columns={"trading_day": "day", "D_op": "FinBERT_D_op"}), on=["ticker", "day"], how="left")
BV = ["lv", "lv_w", "lv_m", "lvol", "lvix", "ln_n"]

L = []
for short, tag in MODELS.items():
    day = pd.read_csv(OUT / f"full_{tag}_stockday.csv", parse_dates=["trading_day"]).rename(columns={"trading_day": "day"})
    P = base_panel.merge(day[["ticker", "day"] + FEATS], on=["ticker", "day"], how="left")
    P = P.dropna(subset=["y_volume", "lv_m"]).copy()
    raw = P[FEATS + ["FinBERT_D_op"]].copy()
    tr = P.text_ok & (P.split == "train")
    for c in FEATS + ["FinBERT_D_op"]:
        P[c] = P[c].fillna(P.loc[tr, c].mean())
        P[c] = (P[c] - P.loc[tr, c].mean()) / P.loc[tr, c].std()

    # 1. volume
    PV = P.copy()
    PV["y"] = PV.y_volume
    b = evaluate(PV, BV)
    L.append(f"== {short} ({tag}) — target: next-day log VOLUME")
    L.append(f"  baseline V test R² {b['r2_test']:.3f}, MSE {b['mse_test']:.4f}  "
             f"(train {int(tr.sum())}, test {int((PV.text_ok & (PV.split == 'test')).sum())} stock-days)")
    L.append(f"  {'+ feature':14s} {'coef':>7s} {'(se)':>7s} {'t':>5s} {'ΔR²':>7s} {'ΔMSE':>8s}  {'95% CI':>17s}")
    for c in FEATS + ["FinBERT_D_op"]:
        m = evaluate(PV, BV + [c])
        gain, lo, hi, _ = bootstrap_mse_gain(PV, BV, BV + [c], n_boot=1000)
        L.append(f"  {c:14s} {m['beta'][c]:7.3f} ({m['se'][c]:5.3f}) {m['beta'][c] / m['se'][c]:5.1f} "
                 f"{m['r2_test'] - b['r2_test']:+7.3f} {gain:8.4f}  [{lo:7.4f}, {hi:7.4f}]")

    # 2. absorption
    u = P.text_ok
    L.append(f"  Spearman ρ with what the market shows TODAY (text universe, raw features):")
    L.append(f"  {'feature':14s} {'today vol':>10s} {'today volume':>13s} {'tweet count':>12s}")
    for c in FEATS:
        x = raw.loc[u, c]
        ok = x.notna()
        r = [spearmanr(x[ok], P.loc[u, col][ok])[0] for col in ["lvol", "lv", "ln_n"]]
        L.append(f"  {c:14s} {r[0]:10.2f} {r[1]:13.2f} {r[2]:12.2f}")
    L.append("")
text = "\n".join(L)
(OUT / "volume_and_absorption.txt").write_text(text + "\n")
print(text)
