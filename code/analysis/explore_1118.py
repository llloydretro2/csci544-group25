"""EXPLORATORY, after all pre-registered results (requests from Mario, 2026-11-17 evening). Not confirmatory.

A. E12 per arm (single call, debate, 3 personas): accuracy and macro-F1 (bullish / bearish / no view) against the
   5-annotator majority, on the 100 annotated tweets (a stratified sample: unweighted numbers).
B. H2c "distance from a human" per judge input (tweets only, + bull, + bear, + both, cases only): mean absolute
   error and Spearman vs EACH single rater (anonymised A/B/C) and vs the 3-rater mean; mean SPLIT shift vs
   tweets only; split by contested / random days. Plus the largest-gap example day.
C. RQ2 in the Antweiler & Frank (2004) Table 9 layout: rows = outcomes (next-day log volatility, next-day log
   volume, mean log volatility over the next 5 days), columns = text features, R² on the right; one block per
   measurement pipeline. E13 (equinxx, 1,249 stock-days; debate / no debate) and E11 (856 stock-days; debate,
   single call, 3 personas, FinBERT) with E11's own pre-specified controls.

    python explore_1118.py   → results/explore_1118.txt, results/explore_1118_*.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from panel import DATA, TICKERS, build_panel, design

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CARC = HERE.parent / "carc"
ANN = HERE.parents[1] / "annotation"
sys.path.insert(0, str(CARC))
import e15_run as e15  # noqa: E402
import e16_run as e16  # noqa: E402
import pilot_v2 as v2  # noqa: E402

MODEL = "qwen2.5-14b-instruct-q4_K_M"
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
L = ["EXPLORATORY ANALYSES (2026-11-18, requests from Mario; after all pre-registered results; not confirmatory)", ""]

# ============================ A. E12 per arm ============================
E = ANN / "2026-10-21-e12-100"
key = pd.read_csv(E / "key.csv").set_index("item")
lab = {}
for f in sorted(E.glob("E12_*.xlsx")):
    if "TEMPLATE" in f.name:
        continue
    df = pd.read_excel(f, sheet_name="Label")
    lab[f.stem.split("_", 1)[1]] = df.set_index("Item")["Label"].astype(str).str.strip().str.lower()
LAB = pd.DataFrame(lab).reindex(key.index)
CATS = ["bullish", "bearish", "no view"]
cnt = pd.DataFrame({c: (LAB == c).sum(1) for c in CATS})
maj = cnt.idxmax(1).where(cnt.max(1) >= 3)                     # 3 of 5 or more; otherwise no majority
RUN = CARC / "results" / f"2026-10-21-full-all-{MODEL}"
p2 = pd.DataFrame(jl(RUN / "phase2.jsonl")).set_index("tid")
cp = p2[["persona1", "persona2", "persona3"]].apply(lambda col: col.map(pp)).mean(axis=1)
key["c_persona"] = key.tid.map(cp)


def side(c, has_view):
    return np.where(~has_view, "no view", np.where(c > .5, "bullish", np.where(c < .5, "bearish", "no view")))


pred = pd.DataFrame({
    "single call": side(key.c_single.values, key.has_view.values),
    "debate": side(key.c_debate.values, key.has_view.values)}, index=key.index)
n_pers = int((key.has_view & key.c_persona.notna()).sum())


def macro_f1(y, p):
    f = []
    for c in CATS:
        tp = ((p == c) & (y == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / max((y == c).sum(), 1)
        f.append(0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    return float(np.mean(f))


ok = maj.notna()
L += ["== A. E12: tweet-level arms vs the 5-annotator majority (100 annotated tweets; stratified sample, unweighted; "
      f"{int(ok.sum())} tweets have a majority of ≥ 3)",
      f"   {'arm':14s} {'accuracy (3 classes)':>22s} {'macro-F1':>9s} {'accuracy on stance tweets (direction)':>40s}"]
st = ok & maj.isin(["bullish", "bearish"])
for a in pred.columns:
    acc = (pred.loc[ok, a] == maj[ok]).mean()
    acc_dir = (pred.loc[st, a] == maj[st]).mean()
    L.append(f"   {a:14s} {acc:22.2f} {macro_f1(maj[ok].values, pred.loc[ok, a].values):9.2f} {acc_dir:40.2f}")
hum = []
for r in LAB.columns:                                       # each annotator vs the majority of the other four
    o = LAB.drop(columns=r)
    oc = pd.DataFrame({c: (o == c).sum(1) for c in CATS})
    om = oc.idxmax(1).where(oc.max(1) >= 3)
    m = om.notna()
    hum.append(((LAB.loc[m, r] == om[m]).mean(), macro_f1(om[m].values, LAB.loc[m, r].values)))
L.append(f"   {'annotators':14s} {min(h[0] for h in hum):.2f}–{max(h[0] for h in hum):.2f} (vs the other four)"
         f"   macro-F1 {min(h[1] for h in hum):.2f}–{max(h[1] for h in hum):.2f}")
L.append("   Note: the stance step (view / no view) is shared by the LLM arms, so they differ only on direction. The sample"
         " over-represents tweets where single call and debate disagree (40 of 100), so these unweighted numbers are lower"
         " than the population-weighted direction accuracy reported in RQ1 (single 95%, debate 94%).")
L.append(f"   3 personas: persona scores link to only {n_pers} of {int(key.has_view.sum())} annotated stance tweets; not evaluated.")
L.append("")

# ============================ B. H2c distance from a human ============================
H2 = ANN / "2026-10-23-h2c-40"
hkey = pd.read_csv(H2 / "key.csv")
hkey["day"] = hkey.ticker + "|" + hkey.date
hkey = hkey.set_index("day")
from openpyxl import load_workbook  # noqa: E402
rat = []
for f in sorted(H2.glob("H2C_*.xlsx")):
    if f.name == "H2C_TEMPLATE.xlsx":
        continue
    for row in load_workbook(f, data_only=True)["Rate"].iter_rows(values_only=True):
        if row[1] == "RATE":
            rat.append({"rater": f.stem[4:], "day_no": int(row[0]), "divided": row[3]})
R = pd.DataFrame(rat)
R["divided"] = pd.to_numeric(R.divided, errors="coerce") / 100
R["day"] = R.day_no.map(hkey.reset_index().set_index("day_no")["day"])
HW = R.pivot(index="day", columns="rater", values="divided").reindex(hkey.index)
HW.columns = [f"Rater {chr(65 + i)}" for i in range(HW.shape[1])]
e16r = {r["uid"]: r for r in jl(e16.out_dir() / "e16.jsonl")}
v1 = {r["uid"]: r for r in jl(e15.out_dir() / "v1.jsonl")}
mod = []
for d in hkey.index:
    tk, dt = d.split("|")
    q, e = v1[f"{tk}|{dt}|v1"], e16r[f"{tk}|{dt}|s0"]
    mod.append({"day": d,
                "tweets only (no debate)": pp(q["plain_split_fwd"]),
                "tweets + bull case": pp(e["bullonly_split"]),
                "tweets + bear case": pp(e["bearonly_split"]),
                "tweets + both cases (debate)": pp(q["debate_split_bullfirst"]),
                "cases only, no tweets": pp(e["argsonly_split"])})
MOD = pd.DataFrame(mod).set_index("day").join(hkey[["stratum", "ticker"]])
CONDS = [c for c in MOD.columns if c not in ("stratum", "ticker")]
STAB = {"tweets only (no debate)": 0.79, "tweets + bull case": 0.53, "tweets + bear case": 0.55,
        "tweets + both cases (debate)": 0.52, "cases only, no tweets": 0.58}     # E16, 200 days (results/e16_*.txt)
HW["3-rater mean"] = HW[[c for c in HW.columns if c.startswith("Rater")]].mean(1)
L.append("== B. H2c: distance from a human, per judge input (40 Top Companies stock-days; same 30 tweets as the model;")
L.append("   SPLIT and human ratings both on 0–1; MAE = mean |model − human|, lower is closer; ρ = Spearman)")
rows = []
for scope, idx in [("all 40 days", MOD.index), ("20 contested days", MOD.index[MOD.stratum == "h2c_differ"]),
                   ("20 random days", MOD.index[MOD.stratum == "h2c_random"])]:
    L.append(f"   -- {scope}")
    hdr = "   " + f"{'judge input':30s}" + "".join(f"{h + ' MAE':>16s}" for h in HW.columns) + \
          f"{'ρ vs mean':>11s}{'mean SPLIT':>12s}{'shift vs tweets only':>22s}{'stability (E16)':>17s}"
    L.append(hdr)
    base = MOD.loc[idx, "tweets only (no debate)"].mean()
    for c in CONDS:
        maes = [float((MOD.loc[idx, c] - HW.loc[idx, h]).abs().mean()) for h in HW.columns]
        rho = spearmanr(MOD.loc[idx, c], HW.loc[idx, "3-rater mean"], nan_policy="omit")[0]
        m = MOD.loc[idx, c].mean()
        L.append("   " + f"{c:30s}" + "".join(f"{x:16.3f}" for x in maes) +
                 f"{rho:11.2f}{m:12.3f}{m - base:+22.3f}{STAB[c]:17.2f}")
        rows.append({"scope": scope, "judge input": c, **{f"MAE vs {h}": x for h, x in zip(HW.columns, maes)},
                     "Spearman vs 3-rater mean": rho, "mean SPLIT": m, "shift vs tweets only": m - base,
                     "stability (E16, 200 days)": STAB[c]})
    raters = [c for c in HW.columns if c.startswith("Rater")]
    hh = [float((HW.loc[idx, a] - HW.loc[idx, b]).abs().mean()) for i, a in enumerate(raters) for b in raters[i + 1:]]
    L.append(f"   {'human vs another human (MAE)':30s} pairs {', '.join(f'{x:.3f}' for x in hh)}; "
             f"mean human rating {HW.loc[idx, '3-rater mean'].mean():.3f}")
pd.DataFrame(rows).to_csv(OUT / "explore_1118_human_distance.csv", index=False)
gap = (MOD["tweets + both cases (debate)"] - HW["3-rater mean"]).abs() - (MOD["tweets only (no debate)"] - HW["3-rater mean"]).abs()
for tag, d in [("debate much closer to the humans than no debate", gap.idxmin()),
               ("debate much further from the humans than no debate", gap.idxmax())]:
    L.append(f"   example ({tag}): {d} [{MOD.loc[d, 'stratum']}]  debate {MOD.loc[d, 'tweets + both cases (debate)']:.2f}, "
             f"no debate {MOD.loc[d, 'tweets only (no debate)']:.2f}, 3-rater mean {HW.loc[d, '3-rater mean']:.2f}")
L.append("")

# ============================ C. RQ2 in the Antweiler & Frank layout ============================
def ols(df, ycol, cols):
    dd = df.dropna(subset=[ycol] + cols)
    X = design(dd, cols)
    y = dd[ycol].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    A = np.linalg.pinv(X.T @ X)
    _, dix = np.unique(dd.day.values, return_inverse=True)
    S = np.zeros((dix.max() + 1, X.shape[1]))
    np.add.at(S, dix, X * resid[:, None])
    G = dix.max() + 1
    se = np.sqrt(np.clip(np.diag(A @ (S.T @ S) @ A), 0, None) * G / max(G - 1, 1))
    k = len(TICKERS)
    return dict(zip(cols, beta[k:])), dict(zip(cols, se[k:])), len(dd), 1 - resid.var() / y.var()


def af_table(df, blocks, outcomes, show):
    recs = []
    for bname, feats in blocks:
        for oname, ycol, ctrl in outcomes:
            b, se, n, r2 = ols(df, ycol, ctrl + feats)
            rec = {"pipeline": bname, "outcome": oname}
            for lab_, col in show(feats):
                rec[lab_] = f"{b[col]:+.3f} ({b[col] / se[col]:.2f})"
            rec["R²"], rec["n"] = round(r2, 4), n
            recs.append(rec)
    return pd.DataFrame(recs)


P13 = pd.read_csv(OUT / f"e13_{MODEL}_stockday.csv", parse_dates=["day"])
BASE = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]
BASE_VOLU = ["lv", "lv_w", "lv_m", "lvol", "lvix", "ln_n", "earn_today", "earn_next"]
outs13 = [("next-day log volatility", "y", [c for c in BASE if c != "ln_n"]),
          ("next-day log volume", "y_volume", [c for c in BASE_VOLU if c != "ln_n"]),
          ("mean log volatility, next 5 days", "y_vol5", [c for c in BASE if c != "ln_n"])]
blocks13 = [("Bull–bear–judge (debate)", ["ln_n", "LEAN_debate", "SPLIT_debate_abn"]),
            ("Judge only (no debate)", ["ln_n", "LEAN_plain", "SPLIT_plain_abn"])]
show13 = lambda f: [("log(1 + tweets)", f[0]), ("Bullishness (LEAN)", f[1]), ("Disagreement (SPLIT)", f[2])]
T13 = af_table(P13, blocks13, outs13, show13)
T13.to_csv(OUT / "explore_1118_rq2_af_e13.csv", index=False)
L += ["== C1. RQ2, Antweiler & Frank layout — E13, equinxx, 1,249 stock-days. Coefficient (t), day-clustered; stock FE;"
      " controls not shown: today's log σ and its 5/22-day means, log VIX, earnings today/tomorrow (volume rows also"
      " control today's log volume and its 5/22-day means). LEAN and SPLIT z-scored.", T13.to_string(index=False), ""]

# E11 with its own pre-specified controls (replicates e11_analysis.py)
P, _ = build_panel()
pr = pd.read_csv(DATA / "prices.csv", parse_dates=["Date"])
pr = pr[pr.ticker.isin(TICKERS)].sort_values(["ticker", "Date"]).copy()
pr["lv"] = np.log(pr.Volume.clip(lower=1))
pr["lvol_all"] = np.log(pr.vol_parkinson.clip(lower=1e-6))
gg = pr.groupby("ticker")
pr["y_volume"] = gg.lv.shift(-1)
pr["lv_w"] = gg.lv.transform(lambda s: s.rolling(5).mean())
pr["lv_m"] = gg.lv.transform(lambda s: s.rolling(22).mean())
pr["y_vol5"] = gg.lvol_all.transform(lambda s: s[::-1].rolling(5).mean()[::-1].shift(-1))
P = P.merge(pr.rename(columns={"Date": "day"})[["ticker", "day", "lv", "lv_w", "lv_m", "y_volume", "y_vol5"]],
            on=["ticker", "day"], how="left")
day = pd.read_csv(OUT / f"e11_{MODEL}_stockday.csv")
day["day"] = pd.to_datetime(day.trading_day)
P = P.merge(day.drop(columns=["trading_day"]), on=["ticker", "day"], how="left")
P = P[P.text_ok].copy().reset_index(drop=True)
P["ln_nview"] = np.log1p(P.n_view.fillna(0))
P["view_share"] = P.view_share.fillna(0)
P["no_view"] = (P.n_view.fillna(0) == 0).astype(float)
ARMS = ["debate", "single", "persona", "finbert"]
for c in [f"{p}_{a}" for p in ("AF", "B") for a in ARMS]:
    P[c] = P[c].fillna(P[c].mean())
    P[c] = (P[c] - P[c].mean()) / P[c].std()
CTRL = ["lvol", "lvol_w", "lvol_m", "lvix", "view_share", "ln_nview", "no_view"]
CTRL_V = ["lv", "lv_w", "lv_m", "lvol", "lvix", "view_share", "ln_nview", "no_view"]
check = ols(P, "y", ["ln_n"] + CTRL + ["AF_debate"])
L.append(f"   check vs official E11 main test: debate AF t = {check[0]['AF_debate'] / check[1]['AF_debate']:.2f} "
         f"(official 2.10), n = {check[2]}")
outs11 = [("next-day log volatility", "y", CTRL), ("next-day log volume", "y_volume", CTRL_V),
          ("mean log volatility, next 5 days", "y_vol5", CTRL)]
names = {"debate": "Bull–bear–judge (debate)", "single": "Single LLM call", "persona": "3 investor personas",
         "finbert": "FinBERT"}
blocks11 = [(names[a], ["ln_n", f"B_{a}", f"AF_{a}"]) for a in ARMS]
show11 = lambda f: [("log(1 + tweets)", f[0]), ("Bullishness (B)", f[1]), ("Disagreement (AF)", f[2])]
T11 = af_table(P, blocks11, outs11, show11)
blocks11n = [(names[a], ["ln_n", f"AF_{a}"]) for a in ARMS]
T11n = af_table(P, blocks11n, outs11[:1], lambda f: [("log(1 + tweets)", f[0]), ("Disagreement (AF)", f[1])])
T11.to_csv(OUT / "explore_1118_rq2_af_e11.csv", index=False)
L += ["== C2. RQ2, Antweiler & Frank layout — E11 tweet-level arms, equinxx, 856 stock-days, E11's own controls (not"
      " shown: today's log σ and 5/22-day means, log VIX, stance share, log(1 + stance tweets), no-stance flag;"
      " volume rows add today's log volume and 5/22-day means). With bullishness B as the sentiment control.",
      T11.to_string(index=False), "", "   Same, next-day volatility, without the bullishness control (the pre-registered main test):",
      T11n.to_string(index=False), ""]

(OUT / "explore_1118.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
