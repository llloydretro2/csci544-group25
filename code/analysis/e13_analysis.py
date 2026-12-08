"""E13: stock-day level debate vs no-debate (pre-specified in project/topic/2026-10-20-e13-prespec.md).

H1  does disagreement between investors predict next-day log volatility?
    PRIMARY (the only primary test): SPLIT_debate_abn, controlling for LEAN_debate, on the 1,249 stock-days.
    Secondary family (Holm): SPLIT_plain_abn; tweet-level SD of c for debate / single / persona / FinBERT (856 days).
    Out of sample: rolling monthly forecast.
H2  does the debate structure add anything?
    H2a PRIMARY: SPLIT_debate_abn with SPLIT_plain_abn (and both LEANs) in one regression.
    H2b rolling forecasts, debate model vs no-debate model, Diebold–Mariano (Newey–West, 5 lags).
    (H2c human ratings and H2d E12 are scored elsewhere.)
Controls: ticker FE + log σ_t + 5- & 22-day mean log σ + log VIX + log(1 + kept tweets) + earnings reaction today /
next day + the arm's own LEAN (sentiment level). Day-clustered SEs.

Measures (§3.4): SPLIT, LEAN = mean of the arm's two versions (one version if the other fails to parse; a row with
neither is left out of that test). LEAN → 2·LEAN − 1. Abnormal = value − mean of the same ticker's previous up-to-22
sample stock-days (needs >= 5, else 0), computed on the 1,249-day sample. Tweet-level SD / MEAN are shrunk toward the
ticker's trailing 22-day mean with weight n / (n + 5) (n = stance tweets; the prior is the overall mean on a ticker's
first day), then made abnormal the same way. Measures are z-scored on the sample they are tested on.

    python e13_analysis.py --shuffle    # pipeline check on targets shuffled within ticker (no real result)
    python e13_analysis.py              # the one real run; refuses until the prompt hash is frozen below
→ results/e13_<model>[_SHUFFLED].txt and results/e13_<model>_stockday[_SHUFFLED].csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from panel import DATA, TICKERS, build_panel, design, earnings_flags

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import e13_day_run as e13  # noqa: E402
import pilot_v2 as v2  # noqa: E402
from e13_pilot_check import CONCEDE  # noqa: E402

FROZEN_HASH = "68e6378239b605f1"   # frozen 2026-10-21 after format pilot 2 passed (prespec revision log)
OUT = HERE / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-14b-instruct-q4_K_M")
ap.add_argument("--run", default=None, help="override the E13 run folder (pipeline tests)")
ap.add_argument("--shuffle", action="store_true")
ap.add_argument("--allow-partial", action="store_true")
args = ap.parse_args()
RUN = Path(args.run) if args.run else CARC / "results" / f"2026-10-21-e13-day-{args.model}"
E11RUN = CARC / "results" / f"2026-10-21-full-all-{args.model}"
SUFFIX = "_SHUFFLED" if args.shuffle else ""

# ---------------- day-level measures ----------------
days = pd.DataFrame([json.loads(l) for l in (RUN / "days.jsonl").read_text(encoding="utf-8").splitlines()])
res = pd.DataFrame([json.loads(l) for l in (RUN / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
res = res.drop_duplicates("uid", keep="last")
hashes = sorted(res.prompt_hash.unique())
if len(hashes) != 1:
    sys.exit(f"results come from more than one prompt version: {hashes}")
if not args.shuffle and (FROZEN_HASH is None or hashes[0] != FROZEN_HASH):
    sys.exit(f"prompt hash {hashes[0]} is not the frozen one ({FROZEN_HASH}); freeze after the pilot before the real run")
d = days.drop(columns="tweets").merge(res, on="uid", how="left")
complete = d[e13.NUMERIC].notna().all().all()
if not complete and not args.allow_partial:
    sys.exit(f"not all records scored: {d.bull.notna().sum()}/{len(d)}")
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
for f in e13.NUMERIC:
    d["v_" + f] = d[f].map(pp)
for arm, (o1, o2) in [("debate", ("bullfirst", "bearfirst")), ("plain", ("fwd", "rev"))]:
    d[f"SPLIT_{arm}"] = d[[f"v_{arm}_split_{o1}", f"v_{arm}_split_{o2}"]].mean(axis=1)
    d[f"LEAN_{arm}"] = 2 * d[[f"v_{arm}_lean_{o1}", f"v_{arm}_lean_{o2}"]].mean(axis=1) - 1
d["bull_concede"] = d.bull.fillna("").map(lambda s: bool(CONCEDE.search(s)))
d["bear_concede"] = d.bear.fillna("").map(lambda s: bool(CONCEDE.search(s)))
main = d[d.set == "main"].copy()
main["day"] = pd.to_datetime(main.date)

# ---------------- tweet-level measures (E11 scores; descriptive, 856 days) ----------------
jl = lambda p: pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])
t = pd.read_csv(E11RUN / "tweets.csv").merge(jl(E11RUN / "phase1.jsonl"), on="tid", how="left") \
      .merge(jl(E11RUN / "phase2.jsonl"), on="tid", how="left")
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
t["c_persona"] = t[["persona1", "persona2", "persona3"]].apply(lambda col: col.map(pp)).mean(axis=1)
fb = pd.read_csv(OUT / "finbert_scores.csv")
fkey = ["ticker", "trading_day", "created_at"]
t = t.sort_values("tid").reset_index(drop=True)
if len(fb) != len(t) or not (t[fkey].astype(str).values == fb[fkey].astype(str).values).all():
    sys.exit("finbert_scores.csv rows do not line up with tweets.csv")
lab = fb[["p_positive", "p_negative", "p_neutral"]].values.argmax(1)
t["fb_view"] = lab != 2
t["c_finbert"] = fb.p_positive.values / (fb.p_positive.values + fb.p_negative.values)
TW_ARMS = ["debate", "single", "persona", "finbert"]
key = ["ticker", "trading_day"]
g = t.groupby(key)
tw = pd.DataFrame({"n_view": g.has_view.sum(), "view_share": g.has_view.mean()})
for a in TW_ARMS:
    m = t.fb_view if a == "finbert" else t.has_view
    s = t[m].groupby(key)[f"c_{a}"]
    tw[f"nst_{a}"] = s.size()
    tw[f"SDraw_{a}"] = s.std(ddof=0)
    tw[f"MEANraw_{a}"] = s.apply(lambda c: (2 * c - 1).mean())
tw = tw.reset_index()
tw["day"] = pd.to_datetime(tw.trading_day)
tw = tw.drop(columns="trading_day").sort_values(["ticker", "day"])
for a in TW_ARMS:
    n = tw[f"nst_{a}"].fillna(0)
    for v in ("SD", "MEAN"):
        raw = tw[f"{v}raw_{a}"].where(n >= 2)
        prior = raw.groupby(tw.ticker).transform(lambda s: s.shift(1).rolling(22, min_periods=1).mean()).fillna(raw.mean())
        w = n / (n + 5)
        tw[f"{v}_{a}"] = np.where(n >= 2, w * raw.fillna(0) + (1 - w) * prior, prior)


# ---------------- panel ----------------
def abnormal(df, col):
    prior = df.groupby("ticker")[col].transform(lambda s: s.shift(1).rolling(22, min_periods=5).mean())
    return (df[col] - prior).where(prior.notna(), 0.0).where(df[col].notna())


P, cut = build_panel()
P = earnings_flags(P[P.n_keep >= e13.MIN_TWEETS])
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
P = P.merge(main[["ticker", "day", "SPLIT_debate", "SPLIT_plain", "LEAN_debate", "LEAN_plain",
                  "bull_concede", "bear_concede"]], on=["ticker", "day"], how="left")
P = P.sort_values(["ticker", "day"]).reset_index(drop=True)
for a in ("debate", "plain"):
    P[f"SPLIT_{a}_abn"] = abnormal(P, f"SPLIT_{a}")
P10 = P[P.n_keep >= 10].merge(tw, on=["ticker", "day"], how="left").reset_index(drop=True)
P10["ln_nview"] = np.log1p(P10.n_view.fillna(0))
P10["view_share"] = P10.view_share.fillna(0)
P10["no_view"] = (P10.n_view.fillna(0) == 0).astype(float)
for a in TW_ARMS:
    P10[f"SD_{a}_abn"] = abnormal(P10, f"SD_{a}")
Z_DAY = ["SPLIT_debate", "SPLIT_plain", "LEAN_debate", "LEAN_plain", "SPLIT_debate_abn", "SPLIT_plain_abn"]
Z_TW = [f"{v}_{a}" for v in ("SD", "MEAN") for a in TW_ARMS] + [f"SD_{a}_abn" for a in TW_ARMS]


def zscore(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = (df[c] - df[c].mean()) / df[c].std()
    return df


P, P10 = zscore(P, Z_DAY), zscore(P10, Z_DAY + Z_TW)
if args.shuffle:
    rng = np.random.default_rng(0)
    for df in (P, P10):
        for ycol in ["y", "y_volume", "y_vol5"]:
            df[ycol] = df.groupby("ticker")[ycol].transform(
                lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).values)
    # the 856-day frame must carry the same shuffled targets as the 1,249-day frame
    P10 = P10.drop(columns=["y", "y_volume", "y_vol5"]).merge(P[["ticker", "day", "y", "y_volume", "y_vol5"]],
                                                              on=["ticker", "day"])

P.to_csv(OUT / f"e13_{args.model}_stockday{SUFFIX}.csv", index=False)     # after shuffling, in a dry run

# ---------------- regression helpers ----------------
def ols(df, ycol, cols, extra_fe=False):
    dd = df.dropna(subset=[ycol] + cols)
    X = design(dd, cols)
    if extra_fe:                                    # day fixed effects (drop one level; ticker FE carry the level)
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
    return (dict(zip(names, beta[:len(names)])), dict(zip(names, se[:len(names)])), len(dd),
            1 - resid.var() / y.var())


def pval(tv):
    return 2 * (1 - norm.cdf(abs(tv)))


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
    return s + f"  ΔR² {r['dr2']:.4f}  (n {r['n']}, controls-only R² {r['r2_0']:.4f})"


def rolling_preds(df, ycol, colsets, start_months=4):
    need = sorted({c for cols in colsets.values() for c in cols})
    dd = df.dropna(subset=[ycol] + need).copy()
    dd["month"] = dd.day.dt.to_period("M")
    months = sorted(dd.month.unique())
    out = []
    for m in months[start_months:]:
        tr, te = dd[dd.month < m], dd[dd.month == m].copy()
        for tag, cols in colsets.items():
            beta = np.linalg.lstsq(design(tr, cols), tr[ycol].values, rcond=None)[0]
            te[f"pred_{tag}"] = design(te, cols) @ beta
        out.append(te[["day", ycol] + [f"pred_{k}" for k in colsets]])
    return pd.concat(out)


def mse_gain(p, ycol, a, b, n_boot=1000):
    """MSE(a) − MSE(b) (positive = b better), with a day-block bootstrap 95% interval."""
    gain = (p[ycol] - p[f"pred_{a}"]) ** 2 - (p[ycol] - p[f"pred_{b}"]) ** 2
    by_day = pd.DataFrame({"day": p.day, "g": gain}).groupby("day").g.agg(["sum", "count"])
    rng = np.random.default_rng(0)
    draws = [by_day.iloc[rng.integers(0, len(by_day), len(by_day))].pipe(lambda s: s["sum"].sum() / s["count"].sum())
             for _ in range(n_boot)]
    return gain.mean(), *np.percentile(draws, [2.5, 97.5])


def diebold_mariano(p, ycol, a, b, lags=5):
    """Daily mean of loss(a) − loss(b); t with Newey–West SE. Positive = b better."""
    gain = (p[ycol] - p[f"pred_{a}"]) ** 2 - (p[ycol] - p[f"pred_{b}"]) ** 2
    x = pd.DataFrame({"day": p.day, "g": gain}).groupby("day").g.mean().sort_index().values
    u, T = x - x.mean(), len(x)
    v = u @ u / T + 2 * sum((1 - k / (lags + 1)) * (u[k:] @ u[:-k] / T) for k in range(1, lags + 1))
    dm = x.mean() / np.sqrt(v / T)
    return x.mean(), dm, pval(dm), T


def r2_of(p, ycol, tag):
    y = p[ycol].values
    return 1 - np.sum((y - p[f"pred_{tag}"]) ** 2) / np.sum((y - y.mean()) ** 2)


# ---------------- run ----------------
BASE = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]
BASE_NOVIX = [c for c in BASE if c != "lvix"]
BASE_VOLU = ["lv", "lv_w", "lv_m", "lvol", "lvix", "ln_n", "earn_today", "earn_next"]
TW_BASE = BASE + ["view_share", "ln_nview", "no_view"]
L = [("DRY RUN — TARGETS SHUFFLED WITHIN TICKER; NOT A RESULT" if args.shuffle else "E13 — REAL RUN"),
     f"run {RUN.name}; prompt hash {hashes[0]} (frozen: {FROZEN_HASH}); all records scored: {complete}",
     f"stock-days {len(P)} (>= 5 tweets), of which {len(P10)} with >= 10; earnings reaction rows: today "
     f"{int(P.earn_today.sum())}, next day {int(P.earn_next.sum())}", ""]

L.append("== H1 PRIMARY: SPLIT_debate_abn → next-day log volatility (controls + LEAN_debate), 1,249 stock-days")
prim = coef_row(P, "y", BASE + ["LEAN_debate"], "SPLIT_debate_abn")
L += ["  " + fmt(prim), ""]

L.append("== H1 SECONDARY (one family, Holm across 5)")
sec = [("SPLIT_plain_abn  (1,249 days)", coef_row(P, "y", BASE + ["LEAN_plain"], "SPLIT_plain_abn"))]
for a in TW_ARMS:
    sec.append((f"SD_{a}_abn  (856 days)", coef_row(P10, "y", TW_BASE + [f"MEAN_{a}"], f"SD_{a}_abn")))
adj = holm(np.array([r["p"] for _, r in sec]))
for (name, r), pa in zip(sec, adj):
    L.append(f"  {name:28s} " + fmt(r, pa))
L.append("")

L.append("== H1 OUT OF SAMPLE: rolling monthly forecast (fit on all earlier months; first 4 months training only)")
rp = rolling_preds(P, "y", {"base_d": BASE + ["LEAN_debate"], "debate": BASE + ["LEAN_debate", "SPLIT_debate_abn"],
                            "base_p": BASE + ["LEAN_plain"], "plain": BASE + ["LEAN_plain", "SPLIT_plain_abn"]})
for arm, base in [("debate", "base_d"), ("plain", "base_p")]:
    gm, lo, hi = mse_gain(rp, "y", base, arm)
    L.append(f"  {arm:7s} n {len(rp)}  R² {r2_of(rp, 'y', base):.4f} → {r2_of(rp, 'y', arm):.4f}  "
             f"MSE gain {gm:+.5f} [{lo:+.5f}, {hi:+.5f}]  (positive = the measure helps)")
L.append("")

L.append("== H2a PRIMARY: debate and no-debate together (controls + both LEANs), 1,249 stock-days")
both = BASE + ["LEAN_debate", "LEAN_plain", "SPLIT_debate_abn", "SPLIT_plain_abn"]
b, se, n, _ = ols(P, "y", both)
for f, tag in [("SPLIT_debate_abn", "β₁ debate beyond no-debate (H2a)"), ("SPLIT_plain_abn", "β₂ no-debate beyond debate")]:
    tv = b[f] / se[f]
    L.append(f"  {tag:34s} coef {b[f]:+.4f} (se {se[f]:.4f})  t {tv:5.2f}  p {pval(tv):.3f}  (n {n})")
L.append("== H2b: rolling forecasts, debate model vs no-debate model (Diebold–Mariano, Newey–West 5 lags)")
gmean, dm, p_dm, T = diebold_mariano(rp, "y", "plain", "debate")
L.append(f"  mean daily loss difference (no-debate − debate) {gmean:+.5f}  DM {dm:5.2f}  p {p_dm:.3f}  ({T} days)")
L.append("")

L.append("== ROBUSTNESS (t-values; H1 = SPLIT_debate_abn alone, H2a = β₁ with no-debate in the model)")


def h2a_t(df, base, sfx="_abn", **kw):
    cols = base + ["LEAN_debate", "LEAN_plain", f"SPLIT_debate{sfx}", f"SPLIT_plain{sfx}"]
    b, se, _, _ = ols(df, "y", cols, **kw)
    return b[f"SPLIT_debate{sfx}"] / se[f"SPLIT_debate{sfx}"]


variants = [
    ("level instead of abnormal", P, BASE, "", {}),
    (">= 10 tweets (856 days, as E11)", P[P.n_keep >= 10], BASE, "_abn", {}),
    ("day fixed effects instead of VIX", P, BASE_NOVIX, "_abn", {"extra_fe": True}),
    ("without earnings-reaction rows", P[(P.earn_today == 0) & (P.earn_next == 0)], BASE, "_abn", {}),
    ("without TSLA", P[P.ticker != "TSLA"], BASE, "_abn", {}),
]
L.append(f"  {'variant':36s} {'H1':>6s} {'H2a':>6s}")
for name, df, base, sfx, kw in variants:
    r = coef_row(df, "y", base + ["LEAN_debate"], f"SPLIT_debate{sfx}", **kw)
    L.append(f"  {name:36s} {r['t']:6.2f} {h2a_t(df, base, sfx, **kw):6.2f}")
r = coef_row(P, "y", BASE, "SPLIT_debate_abn")
L.append(f"  {'without the LEAN control':36s} {r['t']:6.2f}")
L.append("  per ticker (H1 t):  " + "  ".join(
    f"{tk} {coef_row(P[P.ticker == tk], 'y', BASE + ['LEAN_debate'], 'SPLIT_debate_abn')['t']:.2f}" for tk in TICKERS))
L.append("")

L.append("== SECONDARY TARGETS")
for ycol, base, label in [("y_volume", BASE_VOLU, "next-day log volume"), ("y_vol5", BASE, "mean log volatility, next 5 days")]:
    for arm in ("debate", "plain"):
        r = coef_row(P, ycol, base + [f"LEAN_{arm}"], f"SPLIT_{arm}_abn")
        L.append(f"  {label:32s} {arm:7s} " + fmt(r))
L.append("")

L.append("== MEASUREMENT RELIABILITY (no outcome involved)")
sp = lambda a, b_: spearmanr(a, b_, nan_policy="omit")[0]
L.append(f"  order: SPLIT debate bull-first vs bear-first {sp(main.v_debate_split_bullfirst, main.v_debate_split_bearfirst):.2f}; "
         f"plain oldest-first vs newest-first {sp(main.v_plain_split_fwd, main.v_plain_split_rev):.2f}")
L.append(f"         LEAN debate {sp(main.v_debate_lean_bullfirst, main.v_debate_lean_bearfirst):.2f}; "
         f"plain {sp(main.v_plain_lean_fwd, main.v_plain_lean_rev):.2f}")
rs = d[d.set == "resample"][["ticker", "date", "SPLIT_debate", "SPLIT_plain"]].merge(
    d[d.set == "main"][["ticker", "date", "SPLIT_debate", "SPLIT_plain"]], on=["ticker", "date"], suffixes=("_2", "_1"))
L.append(f"  second tweet sample ({len(rs)} days): SPLIT debate {sp(rs.SPLIT_debate_1, rs.SPLIT_debate_2):.2f}, "
         f"plain {sp(rs.SPLIT_plain_1, rs.SPLIT_plain_2):.2f}")
L.append(f"  SPLIT debate vs plain {sp(main.SPLIT_debate, main.SPLIT_plain):.2f} (ρ that drives H2a power); "
         f"SPLIT vs |LEAN|: debate {sp(main.SPLIT_debate, main.LEAN_debate.abs()):.2f}, "
         f"plain {sp(main.SPLIT_plain, main.LEAN_plain.abs()):.2f}")
conc = main.bull_concede | main.bear_concede
L.append(f"  a side concedes no support: bull {main.bull_concede.mean():.1%}, bear {main.bear_concede.mean():.1%}; "
         f"mean SPLIT debate when one concedes {main.SPLIT_debate[conc].mean():.3f} vs not {main.SPLIT_debate[~conc].mean():.3f}")
L.append("  parse failures: " + ", ".join(f"{f} {d['v_' + f].isna().sum()}" for f in e13.NUMERIC))

text = "\n".join(L)
(OUT / f"e13_{args.model}{SUFFIX}.txt").write_text(text + "\n")
print(text)
