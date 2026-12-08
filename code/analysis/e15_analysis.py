"""E15: confirmatory test of the frozen v1 / v2 measures on new data (project/topic/2026-10-21-e15-prespec.md).

Controls (all primary tests): ticker FE + log σ_t + 5- & 22-day mean log σ + log VIX + log(1 + tweets) + earnings
reaction today / next day + the measure's own LEAN and |LEAN| (+ STANCE for v2). Day-clustered SEs.
H1  primary, Holm over {v1, v2}: SPLIT_debate_abn.   Secondary, Holm over {v1, v2}: SPLIT_plain_abn.
H2a primary, Holm over {v1, v2}: SPLIT_debate_abn with SPLIT_plain_abn (and both LEAN, |LEAN|) in the model.
H2b rolling monthly forecasts (first 12 months training only), debate vs no-debate, Diebold–Mariano (NW, 5 lags).
Reported: residual share of SPLIT after the controls; strict E13 replication (v1, LEAN only); robustness; secondary
targets; measurement descriptives.

    python e15_analysis.py --shuffle    # pipeline check on targets shuffled within ticker (no real result)
    python e15_analysis.py              # the one real run
→ results/e15_<model>[_SHUFFLED].txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from panel import build_panel, design, earnings_flags

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import e13_day_run as e13  # noqa: E402
import e14_run as e14  # noqa: E402
import pilot_v2 as v2  # noqa: E402
from e13_pilot_check import CONCEDE  # noqa: E402

V1_HASH, V2_HASH = "68e6378239b605f1", "172f1d919fb472bb"
DATA = HERE.parents[1] / "data" / "processed_e15"
TICKERS = ["AAPL", "AMZN", "GOOGL", "MSFT", "TSLA"]
OUT = HERE / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-14b-instruct-q4_K_M")
ap.add_argument("--run", default=None, help="override the run folder (pipeline tests)")
ap.add_argument("--shuffle", action="store_true")
ap.add_argument("--allow-partial", action="store_true")
ap.add_argument("--drop-ticker", default=None,
                help="rerun every test without this ticker (2026-11-23, midterm feedback: report results without "
                     "TSLA; descriptive robustness, not a new pre-registered test)")
args = ap.parse_args()
RUN = Path(args.run) if args.run else CARC / "results" / f"2026-10-21-e15-{args.model}"
SUFFIX = ("_SHUFFLED" if args.shuffle else "") + (f"_no{args.drop_ticker}" if args.drop_ticker else "")
if args.drop_ticker:
    TICKERS = [t for t in TICKERS if t != args.drop_ticker]
if (e13.PROMPT_HASH, e14.E14_HASH) != (V1_HASH, V2_HASH):
    sys.exit("the prompt code no longer matches the frozen hashes")

# ---------------- measures ----------------
jl = lambda p: pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
days = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "tweets"}
                     for l in (RUN / "e15_days.jsonl").read_text(encoding="utf-8").splitlines()])
res = {p: jl(RUN / f"{p}.jsonl").drop_duplicates("uid", keep="last") for p in ("v1", "v2", "stance", "nospam")}
for p, h, col in [("v1", V1_HASH, "prompt_hash"), ("nospam", V1_HASH, "prompt_hash"),
                  ("v2", V2_HASH, "e14_hash"), ("stance", V2_HASH, "e14_hash")]:
    if set(res[p][col]) != {h}:
        sys.exit(f"{p}.jsonl holds prompt versions {set(res[p][col])}, expected {h}")
need = {"v1": (days.part == "v1").sum(), "v2": (days.part == "v2").sum(), "stance": (days.part == "v1").sum(),
        "nospam": (days.part == "nospam").sum()}
complete = all(len(res[p]) == n for p, n in need.items())
if not complete and not args.allow_partial:
    sys.exit("incomplete: " + ", ".join(f"{p} {len(res[p])}/{n}" for p, n in need.items()))


def v1_scores(r):
    m = lambda a, b: np.nanmean([pp(r[a]), pp(r[b])])
    return {"SPLIT_debate": m("debate_split_bullfirst", "debate_split_bearfirst"),
            "LEAN_debate": 2 * m("debate_lean_bullfirst", "debate_lean_bearfirst") - 1,
            "SPLIT_plain": m("plain_split_fwd", "plain_split_rev"),
            "LEAN_plain": 2 * m("plain_lean_fwd", "plain_lean_rev") - 1,
            "bear_concede": bool(CONCEDE.search(r["bear"] or "")), "bull_concede": bool(CONCEDE.search(r["bull"] or "")),
            "ord_debate": abs(pp(r["debate_split_bullfirst"]) - pp(r["debate_split_bearfirst"]))}


meta = days.set_index("uid")
s1 = pd.DataFrame([{"uid": r.uid, **v1_scores(r._asdict())} for r in res["v1"].itertuples()])
s1[["ticker", "date"]] = s1.uid.str.split("|", expand=True)[[0, 1]]
st = res["stance"].assign(STANCE0=res["stance"].stance.map(pp))[["uid", "STANCE0"]]
s1 = s1.merge(st, on="uid", how="left")
x2 = res["v2"].copy()
x2[["ticker", "date"]] = x2.uid.str.split("|", expand=True)[[0, 1]]
for c in ("debate_split", "plain_split", "debate_lean", "plain_lean", "stance"):
    x2["v_" + c] = x2[c].map(pp)
g2 = x2.groupby(["ticker", "date"]).agg(n2=("uid", "size"), d_split=("v_debate_split", "sum"),
                                         p_split=("v_plain_split", "sum"), d_lean=("v_debate_lean", "sum"),
                                         p_lean=("v_plain_lean", "sum"), stance=("v_stance", "sum")).reset_index()
M = s1.merge(g2, on=["ticker", "date"], how="left")
M["n2"] = M.n2.fillna(0)
k = 1 + M.n2                                         # equal weight per sample; sample 0 = the v1 record
M["SPLIT_debate_v2"] = (M.SPLIT_debate + M.d_split.fillna(0)) / k
M["SPLIT_plain_v2"] = (M.SPLIT_plain + M.p_split.fillna(0)) / k
M["LEAN_debate_v2"] = ((M.LEAN_debate + 1) / 2 + M.d_lean.fillna(0)) / k * 2 - 1
M["LEAN_plain_v2"] = ((M.LEAN_plain + 1) / 2 + M.p_lean.fillna(0)) / k * 2 - 1
M["STANCE_v2"] = (M.STANCE0 + M.stance.fillna(0)) / k
M = M.rename(columns={c: c + "_v1" for c in ("SPLIT_debate", "LEAN_debate", "SPLIT_plain", "LEAN_plain")})
ns = pd.DataFrame([{"uid": r.uid, **v1_scores(r._asdict())} for r in res["nospam"].itertuples()])
ns[["ticker", "date"]] = ns.uid.str.split("|", expand=True)[[0, 1]]
ns = ns.rename(columns={"SPLIT_debate": "SPLIT_debate_ns", "LEAN_debate": "LEAN_debate_ns"})
M = M.merge(ns[["ticker", "date", "SPLIT_debate_ns", "LEAN_debate_ns"]], on=["ticker", "date"], how="left")
M["day"] = pd.to_datetime(M.date)

# ---------------- panel ----------------
P, _ = build_panel(DATA, TICKERS)
P = earnings_flags(P[P.n_keep >= e13.MIN_TWEETS], DATA)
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
P = P.merge(M.drop(columns=["uid", "date"]), on=["ticker", "day"], how="left")
P = P.sort_values(["ticker", "day"]).reset_index(drop=True)


def abnormal(df, col):
    prior = df.groupby("ticker")[col].transform(lambda s: s.shift(1).rolling(22, min_periods=5).mean())
    return (df[col] - prior).where(prior.notna(), 0.0).where(df[col].notna())


VERS = ("v1", "v2")
for v in VERS:
    for a in ("debate", "plain"):
        P[f"SPLIT_{a}_{v}_abn"] = abnormal(P, f"SPLIT_{a}_{v}")
        P[f"ABSLEAN_{a}_{v}"] = P[f"LEAN_{a}_{v}"].abs()
Z = [c for c in P.columns if c.startswith(("SPLIT_", "LEAN_", "ABSLEAN_", "STANCE_"))]
RAW = P.copy()
for c in Z:
    P[c] = (P[c] - P[c].mean()) / P[c].std()
if args.shuffle:
    rng = np.random.default_rng(0)
    for ycol in ["y", "y_volume", "y_vol5"]:
        P[ycol] = P.groupby("ticker")[ycol].transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).values)


# ---------------- regression helpers ----------------
def ols(df, ycol, cols, extra_fe=False):
    dd = df.dropna(subset=[ycol] + cols)
    X = design(dd, cols, TICKERS)
    if extra_fe:
        X = np.column_stack([X, pd.get_dummies(dd.day).iloc[:, 1:].values.astype(float)])
    y = dd[ycol].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    A = np.linalg.pinv(X.T @ X)
    _, dix = np.unique(dd.day.values, return_inverse=True)
    S = np.zeros((dix.max() + 1, X.shape[1]))
    np.add.at(S, dix, X * resid[:, None])
    G = dix.max() + 1
    se = np.sqrt(np.clip(np.diag(A @ (S.T @ S) @ A), 0, None) * G / max(G - 1, 1))
    names = TICKERS + cols
    return dict(zip(names, beta[:len(names)])), dict(zip(names, se[:len(names)])), len(dd), 1 - resid.var() / y.var()


pval = lambda tv: 2 * (1 - norm.cdf(abs(tv)))


def holm(ps):
    order, adj, running = np.argsort(ps), np.empty(len(ps)), 0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1, running)
    return adj


def coef_row(df, ycol, base, feat, **kw):
    b, se, n, r2 = ols(df, ycol, base + [feat], **kw)
    _, _, _, r20 = ols(df.dropna(subset=[feat]), ycol, base, **kw)
    tv = b[feat] / se[feat]
    return {"coef": b[feat], "se": se[feat], "t": tv, "p": pval(tv), "n": n, "dr2": r2 - r20, "r2_0": r20}


def fmt(r, p_adj=None):
    s = (f"coef {r['coef']:+.4f} (se {r['se']:.4f})  95% CI [{r['coef'] - 1.96 * r['se']:+.4f}, "
         f"{r['coef'] + 1.96 * r['se']:+.4f}]  t {r['t']:5.2f}  p {r['p']:.3f}")
    if p_adj is not None:
        s += f"  p Holm {p_adj:.3f}"
    return s + f"  ΔR² {r['dr2']:.4f}  (n {r['n']}, controls R² {r['r2_0']:.4f})"


def rolling_preds(df, ycol, colsets, start_months=12):
    need_cols = sorted({c for cols in colsets.values() for c in cols})
    dd = df.dropna(subset=[ycol] + need_cols).copy()
    dd["month"] = dd.day.dt.to_period("M")
    months = sorted(dd.month.unique())
    out = []
    for m in months[start_months:]:
        tr, te = dd[dd.month < m], dd[dd.month == m].copy()
        for tag, cols in colsets.items():
            beta = np.linalg.lstsq(design(tr, cols, TICKERS), tr[ycol].values, rcond=None)[0]
            te[f"pred_{tag}"] = design(te, cols, TICKERS) @ beta
        out.append(te[["day", ycol] + [f"pred_{k}" for k in colsets]])
    return pd.concat(out)


def mse_gain(p, ycol, a, b, n_boot=1000):
    gain = (p[ycol] - p[f"pred_{a}"]) ** 2 - (p[ycol] - p[f"pred_{b}"]) ** 2
    by_day = pd.DataFrame({"day": p.day, "g": gain}).groupby("day").g.agg(["sum", "count"])
    rng = np.random.default_rng(0)
    draws = [by_day.iloc[rng.integers(0, len(by_day), len(by_day))].pipe(lambda s: s["sum"].sum() / s["count"].sum())
             for _ in range(n_boot)]
    return gain.mean(), *np.percentile(draws, [2.5, 97.5])


def diebold_mariano(p, ycol, a, b, lags=5):
    gain = (p[ycol] - p[f"pred_{a}"]) ** 2 - (p[ycol] - p[f"pred_{b}"]) ** 2
    x = pd.DataFrame({"day": p.day, "g": gain}).groupby("day").g.mean().sort_index().values
    u, T = x - x.mean(), len(x)
    var = u @ u / T + 2 * sum((1 - k / (lags + 1)) * (u[k:] @ u[:-k] / T) for k in range(1, lags + 1))
    dm = x.mean() / np.sqrt(var / T)
    return x.mean(), dm, pval(dm), T


r2_of = lambda p, ycol, tag: 1 - np.sum((p[ycol] - p[f"pred_{tag}"]) ** 2) / np.sum((p[ycol] - p[ycol].mean()) ** 2)

# ---------------- run ----------------
BASE = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]
BASE_NOVIX = [c for c in BASE if c != "lvix"]
BASE_VOLU = ["lv", "lv_w", "lv_m", "lvol", "lvix", "ln_n", "earn_today", "earn_next"]


def ctrl(v, a, base=BASE, sentiment=True):
    c = list(base)
    if sentiment:
        c += [f"LEAN_{a}_{v}", f"ABSLEAN_{a}_{v}"]
    if v == "v2":
        c += ["STANCE_v2"]
    return c


def h2a(df, v, base=BASE, sfx="_abn", **kw):
    cols = list(base) + [f"LEAN_debate_{v}", f"ABSLEAN_debate_{v}", f"LEAN_plain_{v}", f"ABSLEAN_plain_{v}"] + \
           (["STANCE_v2"] if v == "v2" else []) + [f"SPLIT_debate_{v}{sfx}", f"SPLIT_plain_{v}{sfx}"]
    b, se, n, _ = ols(df, "y", cols, **kw)
    f = f"SPLIT_debate_{v}{sfx}"
    g = f"SPLIT_plain_{v}{sfx}"
    return b[f], se[f], b[f] / se[f], b[g] / se[g], n


L = [("DRY RUN — TARGETS SHUFFLED WITHIN TICKER; NOT A RESULT" if args.shuffle else "E15 — REAL RUN")
     + (f" — WITHOUT {args.drop_ticker} (descriptive robustness, 2026-11-23)" if args.drop_ticker else ""),
     f"run {RUN.name}; v1 {V1_HASH}, v2 {V2_HASH}; all parts complete: {complete}",
     f"stock-days {len(P)}; tickers {TICKERS}; earnings reaction rows today {int(P.earn_today.sum())}, "
     f"next day {int(P.earn_next.sum())}", ""]

L.append("== H1 PRIMARY (Holm over v1, v2): SPLIT_debate_abn → next-day log volatility")
prim = {v: coef_row(P, "y", ctrl(v, "debate"), f"SPLIT_debate_{v}_abn") for v in VERS}
adj = holm(np.array([prim[v]["p"] for v in VERS]))
for v, pa in zip(VERS, adj):
    L.append(f"  {v}  " + fmt(prim[v], pa))
L.append("== H1 SECONDARY (Holm over v1, v2): SPLIT_plain_abn")
sec = {v: coef_row(P, "y", ctrl(v, "plain"), f"SPLIT_plain_{v}_abn") for v in VERS}
adj = holm(np.array([sec[v]["p"] for v in VERS]))
for v, pa in zip(VERS, adj):
    L.append(f"  {v}  " + fmt(sec[v], pa))
L.append("== how much of SPLIT is left after the controls (R² of SPLIT_abn on all controls; 1 − R² = share left)")
for v in VERS:
    for a in ("debate", "plain"):
        dd = P.dropna(subset=ctrl(v, a) + [f"SPLIT_{a}_{v}_abn"])
        X = design(dd, ctrl(v, a), TICKERS)
        yv = dd[f"SPLIT_{a}_{v}_abn"].values
        rr = yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0]
        L.append(f"  {v} {a:6s}: R² {1 - rr.var() / yv.var():.3f}  → share left {rr.var() / yv.var():.3f}")
L.append("== strict E13 replication (v1, LEAN only, no |LEAN|)")
L.append("  " + fmt(coef_row(P, "y", BASE + ["LEAN_debate_v1"], "SPLIT_debate_v1_abn")))
L.append("")

L.append("== H1 OUT OF SAMPLE: rolling monthly forecast (first 12 months training only)")
sets = {}
for v in VERS:
    for a in ("debate", "plain"):
        sets[f"b_{a}_{v}"] = ctrl(v, a)
        sets[f"{a}_{v}"] = ctrl(v, a) + [f"SPLIT_{a}_{v}_abn"]
rp = rolling_preds(P, "y", sets)
for v in VERS:
    for a in ("debate", "plain"):
        gm, lo, hi = mse_gain(rp, "y", f"b_{a}_{v}", f"{a}_{v}")
        L.append(f"  {v} {a:6s} n {len(rp)}  R² {r2_of(rp, 'y', f'b_{a}_{v}'):.4f} → {r2_of(rp, 'y', f'{a}_{v}'):.4f}  "
                 f"MSE gain {gm:+.5f} [{lo:+.5f}, {hi:+.5f}]  (positive = helps)")
L.append("")

L.append("== H2a PRIMARY (Holm over v1, v2): debate beyond no-debate")
hh = {v: h2a(P, v) for v in VERS}
adj = holm(np.array([pval(hh[v][2]) for v in VERS]))
for v, pa in zip(VERS, adj):
    b_, se_, t_, t2, n = hh[v]
    L.append(f"  {v}  β₁ debate {b_:+.4f} (se {se_:.4f})  t {t_:5.2f}  p {pval(t_):.3f}  p Holm {pa:.3f}   "
             f"| β₂ no-debate beyond debate t {t2:5.2f}  (n {n})")
L.append("== H2b: Diebold–Mariano, debate model vs no-debate model (positive = debate better)")
for v in VERS:
    gm, dm, pdm, T = diebold_mariano(rp, "y", f"plain_{v}", f"debate_{v}")
    L.append(f"  {v}  mean daily loss difference {gm:+.6f}  DM {dm:5.2f}  p {pdm:.3f}  ({T} days)")
L.append("")

L.append("== ROBUSTNESS (t-values: H1 = SPLIT_debate_abn alone; H2a = β₁)")
L.append(f"  {'variant':38s} {'H1 v1':>7s} {'H1 v2':>7s} {'H2a v1':>7s} {'H2a v2':>7s}")
P["year"] = P.day.dt.year
variants = [("level instead of abnormal", P, BASE, "", {}),
            ("day fixed effects instead of VIX", P, BASE_NOVIX, "_abn", {"extra_fe": True}),
            ("without earnings-reaction rows", P[(P.earn_today == 0) & (P.earn_next == 0)], BASE, "_abn", {}),
            ("without TSLA", P[P.ticker != "TSLA"], BASE, "_abn", {}),
            ("2015–2017", P[P.year <= 2017], BASE, "_abn", {}),
            ("2018–2019", P[P.year >= 2018], BASE, "_abn", {})]
for name, df, base, sfx, kw in variants:
    t1 = [coef_row(df, "y", ctrl(v, "debate", base), f"SPLIT_debate_{v}{sfx}", **kw)["t"] for v in VERS]
    t2 = [h2a(df, v, base, sfx, **kw)[2] for v in VERS]
    L.append(f"  {name:38s} " + " ".join(f"{x:7.2f}" for x in t1 + t2))
t1 = [coef_row(P, "y", ctrl(v, "debate", sentiment=False), f"SPLIT_debate_{v}_abn")["t"] for v in VERS]
L.append(f"  {'without LEAN and |LEAN|':38s} " + " ".join(f"{x:7.2f}" for x in t1))
L.append("  per ticker (H1 t, v1 / v2):  " + "  ".join(
    f"{tk} {coef_row(P[P.ticker == tk], 'y', ctrl('v1', 'debate'), 'SPLIT_debate_v1_abn')['t']:.2f}/"
    f"{coef_row(P[P.ticker == tk], 'y', ctrl('v2', 'debate'), 'SPLIT_debate_v2_abn')['t']:.2f}" for tk in TICKERS))
sub = P[P.SPLIT_debate_ns.notna()].copy()
for c in ("SPLIT_debate_ns", "LEAN_debate_ns"):
    sub[c] = (sub[c] - sub[c].mean()) / sub[c].std()
sub["ABSLEAN_debate_ns"] = sub.LEAN_debate_ns.abs()
r_or = coef_row(sub, "y", BASE + ["LEAN_debate_v1", "ABSLEAN_debate_v1"], "SPLIT_debate_v1")
r_ns = coef_row(sub, "y", BASE + ["LEAN_debate_ns", "ABSLEAN_debate_ns"], "SPLIT_debate_ns")
L.append(f"  spam-free tweets, {len(sub)} random days, v1 level: original t {r_or['t']:.2f} (coef {r_or['coef']:+.4f}) "
         f"vs spam-free t {r_ns['t']:.2f} (coef {r_ns['coef']:+.4f}); corr of the two SPLITs "
         f"{spearmanr(sub.SPLIT_debate_v1, sub.SPLIT_debate_ns, nan_policy='omit')[0]:.2f}")
L.append("")

L.append("== SECONDARY TARGETS (not in any correction family)")
for ycol, base, label in [("y_volume", BASE_VOLU, "next-day log volume"), ("y_vol5", BASE, "mean log volatility, next 5 days")]:
    for v in VERS:
        L.append(f"  {label:32s} {v}  " + fmt(coef_row(P, ycol, ctrl(v, "debate", base), f"SPLIT_debate_{v}_abn")))
L.append("")

L.append("== MEASUREMENT (no outcome involved)")
R = RAW
sp = lambda a, b: spearmanr(R[a], R[b], nan_policy="omit")[0]
L.append(f"  v1 vs v2: debate SPLIT {sp('SPLIT_debate_v1', 'SPLIT_debate_v2'):.2f}, plain {sp('SPLIT_plain_v1', 'SPLIT_plain_v2'):.2f}")
L.append(f"  debate vs plain SPLIT: v1 {sp('SPLIT_debate_v1', 'SPLIT_plain_v1'):.2f}, v2 {sp('SPLIT_debate_v2', 'SPLIT_plain_v2'):.2f}")
L.append(f"  SPLIT vs |LEAN| (debate): v1 {sp('SPLIT_debate_v1', 'ABSLEAN_debate_v1'):.2f}, v2 {sp('SPLIT_debate_v2', 'ABSLEAN_debate_v2'):.2f}; "
         f"SPLIT vs STANCE (v2) {sp('SPLIT_debate_v2', 'STANCE_v2'):.2f}")
L.append(f"  LEAN debate v1: mean {R.LEAN_debate_v1.mean():+.2f}, share of days leaning bearish (< 0) {(R.LEAN_debate_v1 < 0).mean():.1%}")
L.append(f"  concede no support: bull {R.bull_concede.mean():.1%}, bear {R.bear_concede.mean():.1%}; "
         f"mean v1 debate SPLIT when the bear concedes {R.SPLIT_debate_v1[R.bear_concede == True].mean():.3f} "
         f"vs not {R.SPLIT_debate_v1[R.bear_concede == False].mean():.3f}; mean order gap {R.ord_debate.mean():.3f}")
fails = {p: int(sum(pd.isna(pp(x)) for c in res[p].columns if c.startswith(("debate_", "plain_", "stance"))
                    for x in res[p][c])) for p in res}
L.append(f"  parse failures by part: {fails}")

text = "\n".join(L)
(OUT / f"e15_{args.model}{SUFFIX}.txt").write_text(text + "\n")
print(text)
