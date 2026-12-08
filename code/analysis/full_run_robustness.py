"""Robustness for C3: does the null hold on stance-rich days and without TSLA?
Uses results/full_<model>_stockday.csv from full_run_analysis.py. For each subset, baseline B2 is refit
on that subset's training days and scored on its held-out days, with and without each feature.

    python full_run_robustness.py
"""
from pathlib import Path

import pandas as pd

from panel import build_panel, evaluate, bootstrap_mse_gain

OUT = Path(__file__).resolve().parent / "results"
B2 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n"]
L = []
for tag in ["qwen2.5-14b-instruct-q4_K_M", "qwen2.5-7b-instruct-q8_0"]:
    day = pd.read_csv(OUT / f"full_{tag}_stockday.csv", parse_dates=["trading_day"]).rename(columns={"trading_day": "day"})
    base_panel, cut = build_panel()
    P = base_panel.merge(day, on=["ticker", "day"], how="left")
    L.append(f"== {tag}")
    for label, cond in [("all text-universe days", P.text_ok),
                        ("days with >= 5 stance tweets", P.text_ok & (P.n_view >= 5)),
                        ("days with >= 8 stance tweets", P.text_ok & (P.n_view >= 8)),
                        ("without TSLA", P.text_ok & (P.ticker != "TSLA"))]:
        Q = P.copy()
        Q["text_ok"] = cond.fillna(False)
        tr = Q.text_ok & (Q.split == "train")
        for c in ["D_debate", "D_single", "AF_debate"]:
            Q[c] = Q[c].fillna(Q.loc[tr, c].mean())
            Q[c] = (Q[c] - Q.loc[tr, c].mean()) / Q.loc[tr, c].std()
        n_tr, n_te = int(tr.sum()), int((Q.text_ok & (Q.split == "test")).sum())
        b = evaluate(Q, B2)
        row = f"  {label:30s} train {n_tr:4d} / test {n_te:3d} | B2 R² {b['r2_test']:.3f}"
        for c in ["D_debate", "D_single", "AF_debate"]:
            m = evaluate(Q, B2 + [c]); g, lo, hi, p0 = bootstrap_mse_gain(Q, B2, B2 + [c], n_boot=1000)
            row += f" | {c} t={m['beta'][c] / m['se'][c]:4.1f} ΔR²={m['r2_test'] - b['r2_test']:+.3f}"
        L.append(row)
    L.append("")
text = "\n".join(L)
(OUT / "full_run_robustness.txt").write_text(text + "\n")
print(text)
