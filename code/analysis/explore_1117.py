"""EXPLORATORY, after all pre-registered results (2026-11-17 meeting with Mario). Nothing here is a confirmatory test.

1. Day-level split-half stability for every E11 arm (debate, single call, 3 personas, FinBERT), equinxx:
   split each stock-day's tweets into two random halves, compute the day's Antweiler–Frank disagreement (AF) and
   net bullishness (B) from each half, correlate the halves across days (Spearman), average over 50 splits,
   and step up to full length with Spearman–Brown. Gives every arm a stability number on the same footing.
2. H2c (40 Top Companies stock-days, 3 raters): how close is each condition to a single human rater, compared with
   how close the raters are to each other? Raters are anonymised (Rater A/B/C); only aggregates are written.
3. RQ2 regression tables in the layout of Antweiler & Frank (2004): rows = features, columns = models, cells =
   coefficient (t), with n and R². E13 stock-day panel (equinxx, 1,249 days) and E11 tweet-level arms (856 days).

    python explore_1117.py    → results/explore_1117.txt, results/explore_1117_rq2_e13.csv, ..._rq2_e11.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from panel import TICKERS, design

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CARC = HERE.parent / "carc"
ANN = HERE.parents[1] / "annotation"
sys.path.insert(0, str(CARC))
import e15_run as e15  # noqa: E402
import e16_run as e16  # noqa: E402
import pilot_v2 as v2  # noqa: E402

MODEL = "qwen2.5-14b-instruct-q4_K_M"
L = ["EXPLORATORY ANALYSES (2026-11-17, after all pre-registered results; not confirmatory)", ""]
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

# ============================ 1. split-half stability, E11 arms ============================
RUN = CARC / "results" / f"2026-10-21-full-all-{MODEL}"
tw = pd.read_csv(RUN / "tweets.csv")
p1, p2 = pd.DataFrame(jl(RUN / "phase1.jsonl")), pd.DataFrame(jl(RUN / "phase2.jsonl"))
t = tw.merge(p1, on="tid", how="left").merge(p2, on="tid", how="left").sort_values("tid").reset_index(drop=True)
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
t["c_persona"] = t[["persona1", "persona2", "persona3"]].apply(lambda col: col.map(pp)).mean(axis=1)
fb = pd.read_csv(OUT / "finbert_scores.csv")
fkey = ["ticker", "trading_day", "created_at"]
assert len(fb) == len(t) and (t[fkey].astype(str).values == fb[fkey].astype(str).values).all()
lab = fb[["p_positive", "p_negative", "p_neutral"]].values.argmax(1)
t["finbert_side"] = np.select([lab == 0, lab == 1], [1, -1], 0)
for a in ["debate", "single", "persona"]:
    c = t[f"c_{a}"].where(t.has_view)
    t[f"{a}_side"] = np.select([c > .5, c < .5], [1, -1], 0)
ARMS = ["debate", "single", "persona", "finbert"]
key = ["ticker", "trading_day"]


def day_measures(df):
    g = df.groupby(key)
    out = {}
    for a in ARMS:
        nb = g[f"{a}_side"].apply(lambda s: (s == 1).sum())
        ne = g[f"{a}_side"].apply(lambda s: (s == -1).sum())
        tot = (nb + ne).replace(0, np.nan)
        out[f"B_{a}"] = (nb - ne) / tot
        out[f"AF_{a}"] = np.sqrt(1 - out[f"B_{a}"] ** 2)
    return pd.DataFrame(out)


rng = np.random.default_rng(0)
N_SPLIT = 50
res = {f"{m}_{a}": [] for m in ("AF", "B") for a in ARMS}
nused = {k: [] for k in res}
for s in range(N_SPLIT):
    half = t.groupby(key).cumcount()                         # placeholder index, replaced by a random draw
    half = pd.Series(rng.random(len(t)) < 0.5, index=t.index)
    h1, h2 = day_measures(t[half]), day_measures(t[~half])
    j = h1.join(h2, lsuffix="_1", rsuffix="_2", how="inner")
    for k in res:
        x = j[[f"{k}_1", f"{k}_2"]].dropna()
        nused[k].append(len(x))
        res[k].append(spearmanr(x.iloc[:, 0], x.iloc[:, 1])[0] if len(x) > 10 else np.nan)
sb = lambda r: 2 * r / (1 + r)
L += ["== 1. Day-level split-half stability, E11 arms (equinxx; tweets split at random within each stock-day, "
      f"{N_SPLIT} splits; days where both halves have ≥ 1 stance tweet for that arm)",
      f"   {'measure':22s} {'half vs half':>12s} {'full length (Spearman–Brown)':>30s} {'days used':>10s}"]
names = {"debate": "debate", "single": "single call", "persona": "3 personas", "finbert": "FinBERT"}
for m, label in [("AF", "disagreement (AF)"), ("B", "net bullishness (B)")]:
    for a in ARMS:
        r = float(np.nanmean(res[f"{m}_{a}"]))
        L.append(f"   {label + ', ' + names[a]:34s} {r:6.2f} {sb(r):18.2f} {int(np.mean(nused[f'{m}_{a}'])):14d}")
L.append(f"   stock-days with any tweets: {t.groupby(key).ngroups}; share of stance tweets that are bullish "
         f"(debate): {(t.debate_side == 1).sum() / ((t.debate_side != 0).sum()):.3f}")
L.append("")

# ============================ 2. H2c: each condition vs single raters ============================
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
R["divided"] = pd.to_numeric(R.divided, errors="coerce")
R["day"] = R.day_no.map(hkey.reset_index().set_index("day_no")["day"])
HW = R.pivot(index="day", columns="rater", values="divided").reindex(hkey.index)
HW.columns = [f"Rater {chr(65 + i)}" for i in range(HW.shape[1])]        # anonymise
RUN16, RUN15 = e16.out_dir(), e15.out_dir()
e16r = {r["uid"]: r for r in jl(RUN16 / "e16.jsonl")}
v1 = {r["uid"]: r for r in jl(RUN15 / "v1.jsonl")}
mod = []
for d in hkey.index:
    tk, dt = d.split("|")
    q, e = v1[f"{tk}|{dt}|v1"], e16r[f"{tk}|{dt}|s0"]
    mod.append({"day": d,
                "tweets + both cases (debate)": (pp(q["debate_split_bullfirst"]) + pp(q["debate_split_bearfirst"])) / 2,
                "tweets + bull case only": pp(e["bullonly_split"]),
                "tweets + bear case only": pp(e["bearonly_split"]),
                "tweets only (no debate)": (pp(q["plain_split_fwd"]) + pp(q["plain_split_rev"])) / 2,
                "cases only, no tweets": pp(e["argsonly_split"])})
MOD = pd.DataFrame(mod).set_index("day").join(hkey[["stratum"]])
sp = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
raters = list(HW.columns)
L.append("== 2. H2c: closeness to a single human rater (Spearman over days, averaged over the 3 raters)")
L.append("   Human reference = each rater vs each other rater (the closest thing to a human 'stability').")
for scope, idx in [("all 40 days", MOD.index), ("random 20 days", MOD.index[MOD.stratum == "h2c_random"])]:
    hh = [sp(HW.loc[idx, a], HW.loc[idx, b]) for i, a in enumerate(raters) for b in raters[i + 1:]]
    L.append(f"   -- {scope}")
    L.append(f"   {'human vs another human':34s} mean {np.mean(hh):5.2f}   pairs {', '.join(f'{x:.2f}' for x in hh)}")
    for c in [c for c in MOD.columns if c != "stratum"]:
        per = [sp(MOD.loc[idx, c], HW.loc[idx, r]) for r in raters]
        L.append(f"   {c:34s} mean {np.mean(per):5.2f}   per rater {', '.join(f'{x:.2f}' for x in per)}")
L.append("   Reading: a condition is 'as close as a human' if its mean reaches the human-vs-human mean. Raters agree"
         " poorly (ICC 0.35 < 0.50), so this is descriptive only.")
L.append("")

# ============================ 3. RQ2 regression tables (Antweiler & Frank layout) ============================
P = pd.read_csv(OUT / f"e13_{MODEL}_stockday.csv", parse_dates=["day"])
BASE = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]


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


def table(df, models, ycol="y"):
    rows = list(dict.fromkeys(c for _, cols in models for c in cols))
    out = pd.DataFrame(index=rows + ["n", "R²"], columns=[m for m, _ in models], dtype=object)
    for m, cols in models:
        b, se, n, r2 = ols(df, ycol, cols)
        for c in cols:
            out.loc[c, m] = f"{b[c]:+.3f} ({b[c] / se[c]:.2f})"
        out.loc["n", m], out.loc["R²", m] = n, f"{r2:.4f}"
    return out.fillna("")


e13_models = [("(1) market", BASE),
              ("(2) + sentiment", BASE + ["LEAN_debate"]),
              ("(3) + debate SPLIT, no sentiment", BASE + ["SPLIT_debate_abn"]),
              ("(4) + debate SPLIT + sentiment", BASE + ["LEAN_debate", "SPLIT_debate_abn"]),
              ("(5) + no-debate SPLIT + sentiment", BASE + ["LEAN_plain", "SPLIT_plain_abn"]),
              ("(6) both SPLITs + both sentiments", BASE + ["LEAN_debate", "LEAN_plain", "SPLIT_debate_abn", "SPLIT_plain_abn"])]
T13 = table(P, e13_models)
T13.to_csv(OUT / "explore_1117_rq2_e13.csv")
L += ["== 3a. RQ2 regression table, E13 (equinxx stock-days): next-day log volatility; coefficient (t), day-clustered;"
      " stock fixed effects in every model; SPLIT and LEAN z-scored", T13.to_string(), ""]

E11 = pd.read_csv(OUT / f"e11_{MODEL}_stockday.csv")
E11["day"] = pd.to_datetime(E11.trading_day)
Q = P.merge(E11[["ticker", "day", "n_view", "view_share"] + [f"AF_{a}" for a in ARMS] + [f"B_{a}" for a in ARMS]],
            on=["ticker", "day"], how="inner")
Q["ln_nview"], Q["no_view"] = np.log1p(Q.n_view.fillna(0)), (Q.n_view.fillna(0) == 0).astype(float)
Q["view_share"] = Q.view_share.fillna(0)
for c in [f"{p}_{a}" for p in ("AF", "B") for a in ARMS]:
    Q[c] = Q[c].fillna(Q[c].mean())
    Q[c] = (Q[c] - Q[c].mean()) / Q[c].std()
TWB = BASE + ["view_share", "ln_nview", "no_view"]
e11_models = [("market only", TWB)]
for a in ARMS:
    e11_models += [(f"{names[a]}: AF", TWB + [f"AF_{a}"]), (f"{names[a]}: AF + B", TWB + [f"B_{a}", f"AF_{a}"])]
T11 = table(Q, e11_models)
T11.to_csv(OUT / "explore_1117_rq2_e11.csv")
L += [f"== 3b. RQ2 regression table, E11 tweet-level arms (equinxx, {len(Q)} stock-days with ≥ 10 tweets): AF = "
      "Antweiler–Frank disagreement, B = net bullishness (the sentiment control); coefficient (t)", T11.to_string(), ""]

(OUT / "explore_1117.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
