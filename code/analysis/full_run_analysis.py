"""C3: the main test (RQ2). Does debate-measured disagreement predict next-day volatility on unseen days?

Input: the full run (../carc/full_run.py) for one model — up to 50 kept tweets on each of the 856 stock-days;
stance check + single call on every tweet; personas + debate (both argument orders) on stance tweets.

Per tweet: c = P(bullish) from each arm, d = 1 − |2c − 1|. Per stock-day (stance tweets only unless noted):

  within-tweet disagreement (how contested each tweet is)
    D_debate        mean d of the judge's c averaged over both argument orders      ← the debate measure
    D_debate_one    same, original argument order only
    D_single        mean d of a single call
    D_persona       mean d of the 3 personas' averaged c
    P_spread        mean std of the 3 personas' c (how prior work measures disagreement)
    D_single_all    mean d of a single call over ALL tweets (no stance filter, as in naive pipelines)
  across-tweet disagreement (how much different posters disagree; Antweiler & Frank 2004)
    AF_debate, AF_single   sqrt(1 − B²), B = (n_bull − n_bear)/(n_bull + n_bear), sides from c > / < 0.5
  view_share        share of tweets with a stance

Days with no stance tweet get the training mean for stance-based features (and keep view_share = 0).
Each feature is z-scored on training days and added to the baselines from panel.py (B1, B2).
Reported on the 194 held-out stock-days: coefficient (per 1 train-sd, day-clustered SE), test R²,
ΔMSE = MSE(base) − MSE(base + feature) with a day-block bootstrap 95% interval.
FinBERT's best measure (D_op, stance-like: non-neutral tweets) is included for comparison.

    python full_run_analysis.py qwen2.5-14b-instruct-q4_K_M
    python full_run_analysis.py qwen2.5-7b-instruct-q8_0
→ results/full_<model>_stockday.csv, results/full_<model>_rq2.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from panel import build_panel, evaluate, bootstrap_mse_gain, fit, predict

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import pilot_v2 as v2  # noqa: E402

OUT = HERE / "results"
TAG = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-14b-instruct-q4_K_M"
RUN = CARC / "results" / f"2026-10-20-full-{TAG}"


def jl(p):
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])


tw = pd.read_csv(RUN / "tweets.csv")
p1, p2 = jl(RUN / "phase1.jsonl"), jl(RUN / "phase2.jsonl")
t = tw.merge(p1, on="tid", how="left").merge(p2, on="tid", how="left")
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
t["c_single"] = t.single.map(lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan)
for i in (1, 2, 3):
    t[f"c_p{i}"] = t[f"persona{i}"].map(lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan)
t["c_persona"] = t[["c_p1", "c_p2", "c_p3"]].mean(axis=1)
t["p_spread"] = t[["c_p1", "c_p2", "c_p3"]].std(axis=1, ddof=0)
for k in ("debate", "debate_swap"):
    t[f"c_{k}"] = t[k].map(lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan)
t["c_debate_avg"] = t[["c_debate", "c_debate_swap"]].mean(axis=1)
d = lambda c: 1 - (2 * c - 1).abs()
for src, dst in [("c_single", "d_single"), ("c_persona", "d_persona"), ("c_debate_avg", "d_debate"), ("c_debate", "d_debate_one")]:
    t[dst] = d(t[src])

key = ["ticker", "trading_day"]
g_all = t.groupby(key)
v = t[t.has_view]
g = v.groupby(key)


def af(c):
    c = c.dropna()
    nb, ne = (c > .5).sum(), (c < .5).sum()
    return np.sqrt(1 - ((nb - ne) / (nb + ne)) ** 2) if nb + ne else np.nan


day = pd.DataFrame({"n": g_all.size(), "view_share": g_all.has_view.mean(), "D_single_all": g_all.d_single.mean()})
day = day.join(pd.DataFrame({"n_view": g.size(), "D_debate": g.d_debate.mean(), "D_debate_one": g.d_debate_one.mean(),
                             "D_single": g.d_single.mean(), "D_persona": g.d_persona.mean(), "P_spread": g.p_spread.mean(),
                             "AF_debate": g.c_debate_avg.apply(af), "AF_single": g.c_single.apply(af)}))
day["n_view"] = day.n_view.fillna(0).astype(int)
day = day.reset_index()
day.to_csv(OUT / f"full_{TAG}_stockday.csv", index=False)

panel, cut = build_panel()
day["day"] = pd.to_datetime(day.trading_day)
panel = panel.merge(day.drop(columns="trading_day"), on=["ticker", "day"], how="left")
fb = pd.read_csv(OUT / "stockday_finbert.csv", parse_dates=["trading_day"])[["ticker", "trading_day", "D_op"]]
panel = panel.merge(fb.rename(columns={"trading_day": "day", "D_op": "FinBERT_D_op"}), on=["ticker", "day"], how="left")

FEATS = ["D_debate", "D_debate_one", "D_single", "D_persona", "P_spread", "D_single_all",
         "AF_debate", "AF_single", "view_share", "FinBERT_D_op"]
tr = panel.text_ok & (panel.split == "train")
raw = panel[FEATS].copy()
for c in FEATS:
    panel[c] = panel[c].fillna(panel.loc[tr, c].mean())
    panel[c] = (panel[c] - panel.loc[tr, c].mean()) / panel.loc[tr, c].std()

B1 = ["lvol", "lvix", "ln_n"]
B2 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n"]
u = panel[panel.text_ok]
L = [f"Model {TAG}: {len(t)} tweets, stance tweets {t.has_view.sum()} ({t.has_view.mean():.0%}); "
     f"stock-days {len(day)}, with ≥1 stance tweet {(day.n_view > 0).sum()}, median stance tweets/day {day.n_view.median():.0f}",
     f"Held-out: train < {cut:%Y-%m-%d} ≤ test ({(u.split == 'test').sum()} test stock-days).",
     "Coefficient per 1 train-sd (day-clustered SE). ΔMSE > 0 means the feature helps; 95% CI from a day-block bootstrap.", ""]
for bname, base in [("B2 (past vol + VIX + tweet count + weekly/monthly vol)", B2), ("B1 (past vol + VIX + tweet count)", B1)]:
    b = evaluate(panel, base)
    L.append(f"{bname}: test R² {b['r2_test']:.3f}, MSE {b['mse_test']:.4f}")
    L.append(f"  {'+ feature':16s} {'coef':>7s} {'(se)':>7s} {'t':>5s} {'R² test':>8s} {'ΔMSE':>8s}  {'95% CI':>17s}  P(ΔMSE≤0)")
    for f in FEATS + [["D_debate", "D_single"], ["D_debate", "view_share"]]:
        cols = base + (f if isinstance(f, list) else [f])
        m = evaluate(panel, cols)
        k = f[0] if isinstance(f, list) else f
        gain, lo, hi, p0 = bootstrap_mse_gain(panel, base, cols)
        name = "+".join(f) if isinstance(f, list) else f
        L.append(f"  {name:16s} {m['beta'][k]:7.3f} ({m['se'][k]:5.3f}) {m['beta'][k] / m['se'][k]:5.1f} {m['r2_test']:8.3f} "
                 f"{gain:8.4f}  [{lo:7.4f}, {hi:7.4f}]  {p0:.2f}")
    L.append("")

# in-sample association on training days (does D relate to the baseline's surprise at all?)
trn = panel[tr].copy()
beta, _ = fit(trn, B2)
trn["resid"] = trn.y - predict(trn, B2, beta)
L.append("Training days: Spearman ρ between each raw feature and the B2 residual (next-day volatility surprise)")
from scipy.stats import spearmanr  # noqa: E402
for f in FEATS:
    x = raw.loc[trn.index, f]
    ok = x.notna()
    rho, p = spearmanr(x[ok], trn.resid[ok])
    L.append(f"  {f:16s} ρ = {rho:6.3f}  (p {p:.3f}, n {ok.sum()})")
L += ["", "Correlations between raw daily features (text universe):",
      raw[panel.text_ok].corr(method="spearman").round(2).to_string()]
text = "\n".join(L)
(OUT / f"full_{TAG}_rq2.txt").write_text(text + "\n")
print(text)
