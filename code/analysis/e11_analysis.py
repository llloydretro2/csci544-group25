"""E11: the redesigned main test (pre-specified in project/topic/2026-10-20-main-experiment-redesign.md §4b).

Question (H2a): does disagreement BETWEEN investors' tweets predict next-day volatility beyond market controls?
Question (H2b): is that disagreement more useful when each tweet's stance comes from the debate than from a
single call, personas or FinBERT?

Data: all kept tweets on the 856 stock-days (≈ 49,900), 14B (results/2026-10-21-full-all-<model>).
Per tweet, each arm's side: bullish if c > 0.5, bearish if c < 0.5 (c = 0.5 not counted).
  debate   c = mean of the judge's two argument orders     (LLM stance tweets only)
  single   c from one call                                  (LLM stance tweets only)
  persona  c = mean of the 3 personas                       (LLM stance tweets only)
  finbert  argmax label; neutral not counted                (all tweets; FinBERT's own notion of stance)
Daily disagreement (primary): Antweiler & Frank, AF = sqrt(1 − B²), B = (n_bull − n_bear) / (n_bull + n_bear).

PRIMARY TEST: full-sample predictive regression over the 856 stock-days, day-clustered SEs:
  y = next-day log volatility ~ ticker FE + log σ_t + 5- & 22-day mean log σ + log VIX + log(1+tweets)
                                + stance share + log(1+stance tweets) + [no stance tweet] + AF_arm (z-scored)
  one regression per arm; Holm correction across the 4 arms; plus debate and single together.
SECONDARY: (1) rolling forecast — each month predicted from a model fit on all earlier months; (2) the first
version's 70/30 split. ROBUSTNESS: 3-day pooled AF; std of c; shrunk AF (Beta(1,1)); days with >= 5 stance tweets;
without TSLA; per ticker; AF controlling for net bullishness B. SECONDARY MEASURE: log(1 + bearish stance tweets).
SECONDARY TARGETS: next-day log volume; mean log volatility over the next 5 days.
(B control and the bearish-count measure were added on 2026-10-20 before any real outcome was analysed, after seeing
that 92.5% of stance tweets are bullish and AF = 0 on 71% of stock-days.)

    python e11_analysis.py --shuffle    # pipeline check on a target shuffled within ticker (no real result)
    python e11_analysis.py              # the one real run, after all tweets are scored
→ results/e11_<model>[ _SHUFFLED].txt and results/e11_<model>_stockday.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from panel import DATA, TICKERS, build_panel, design

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import pilot_v2 as v2  # noqa: E402

OUT = HERE / "results"
ARMS = ["debate", "single", "persona", "finbert"]
CTRL = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "view_share", "ln_nview", "no_view"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-14b-instruct-q4_K_M")
ap.add_argument("--shuffle", action="store_true")
ap.add_argument("--allow-partial", action="store_true", help="run even if not all tweets are scored (debug only)")
args = ap.parse_args()
RUN = CARC / "results" / f"2026-10-21-full-all-{args.model}"
SUFFIX = "_SHUFFLED" if args.shuffle else ""

# ---------------- per-tweet sides ----------------
jl = lambda p: pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])
tw = pd.read_csv(RUN / "tweets.csv")
p1, p2 = jl(RUN / "phase1.jsonl"), jl(RUN / "phase2.jsonl")
t = tw.merge(p1, on="tid", how="left").merge(p2, on="tid", how="left")
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
n_stance, n_p2 = int(t.has_view.sum()), int(t.debate.notna().sum())
complete = t.view.notna().all() and n_p2 == n_stance
if not complete and not args.allow_partial:
    sys.exit(f"not all tweets scored yet: phase 1 {t.view.notna().sum()}/{len(t)}, phase 2 {n_p2}/{n_stance}")
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
t["c_persona"] = t[["persona1", "persona2", "persona3"]].apply(lambda col: col.map(pp)).mean(axis=1)
# FinBERT scores were written in the same row order as tweets.csv (same filter on tweets_clean.csv); 162 rows share
# (ticker, day, timestamp), so align by position after checking the order matches, instead of merging on keys.
fb = pd.read_csv(OUT / "finbert_scores.csv")
fkey = ["ticker", "trading_day", "created_at"]
t = t.sort_values("tid").reset_index(drop=True)
if len(fb) != len(t) or not (t[fkey].astype(str).values == fb[fkey].astype(str).values).all():
    sys.exit("finbert_scores.csv rows do not line up with tweets.csv; rerun finbert_score.py")
for c in ["p_positive", "p_negative", "p_neutral"]:
    t[c] = fb[c].values
lab = t[["p_positive", "p_negative", "p_neutral"]].values.argmax(1)
t["fb_side"] = np.select([lab == 0, lab == 1], [1, -1], 0)
for a in ["debate", "single", "persona"]:
    c = t[f"c_{a}"].where(t.has_view)
    t[f"{a}_side"] = np.select([c > .5, c < .5], [1, -1], 0)
t["finbert_side"] = t.fb_side


# ---------------- daily features ----------------
def af(nb, ne, shrink=False):
    if shrink:
        p = (nb + 1) / (nb + ne + 2)
        return np.sqrt(1 - (2 * p - 1) ** 2)
    tot = nb + ne
    return np.sqrt(1 - ((nb - ne) / tot.replace(0, np.nan)) ** 2)


key = ["ticker", "trading_day"]
g = t.groupby(key)
day = pd.DataFrame({"n": g.size(), "n_view": g.has_view.sum(), "view_share": g.has_view.mean()})
for a in ARMS:
    nb = g[f"{a}_side"].apply(lambda s: (s == 1).sum())
    ne = g[f"{a}_side"].apply(lambda s: (s == -1).sum())
    day[f"nb_{a}"], day[f"ne_{a}"] = nb, ne
    day[f"AF_{a}"] = af(nb, ne)
    day[f"AFs_{a}"] = af(nb, ne, shrink=True)
    day[f"B_{a}"] = (nb - ne) / (nb + ne).replace(0, np.nan)
    day[f"NBEAR_{a}"] = np.log1p(ne)
for a in ["debate", "single", "persona"]:
    day[f"SD_{a}"] = t[t.has_view].groupby(key)[f"c_{a}"].std(ddof=0)
day = day.reset_index()
day["day"] = pd.to_datetime(day.trading_day)
day = day.sort_values(["ticker", "day"])
for a in ARMS:                                    # 3-day pooled counts (t-2 .. t), per ticker
    nb3 = day.groupby("ticker")[f"nb_{a}"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    ne3 = day.groupby("ticker")[f"ne_{a}"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    day[f"AF3_{a}"] = af(nb3, ne3)
day.drop(columns="day").to_csv(OUT / f"e11_{args.model}_stockday{SUFFIX}.csv", index=False)

# ---------------- panel + targets ----------------
P, cut = build_panel()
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
P = P.merge(day.drop(columns=["trading_day"]), on=["ticker", "day"], how="left")
P = P[P.text_ok].copy().reset_index(drop=True)
P["ln_nview"] = np.log1p(P.n_view.fillna(0))
P["view_share"] = P.view_share.fillna(0)
P["no_view"] = (P.n_view.fillna(0) == 0).astype(float)
FEATS = [f"{p}_{a}" for p in ["AF", "AFs", "AF3", "B", "NBEAR"] for a in ARMS] + [f"SD_{a}" for a in ["debate", "single", "persona"]]
for c in FEATS:
    P[c + "_raw"] = P[c]
    P[c] = P[c].fillna(P[c].mean())
    P[c] = (P[c] - P[c].mean()) / P[c].std()

if args.shuffle:                                  # pipeline check: break the link to the outcome
    rng = np.random.default_rng(0)
    for ycol in ["y", "y_volume", "y_vol5"]:
        P[ycol] = P.groupby("ticker")[ycol].transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).values)


# ---------------- regression helpers ----------------
def ols(df, ycol, cols):
    d = df.dropna(subset=[ycol] + cols)
    X, y = design(d, cols), d[ycol].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1],) * 2)
    for _, idx in d.groupby("day").indices.items():
        u = X[idx].T @ resid[idx]
        meat += np.outer(u, u)
    G = d.day.nunique()
    se = np.sqrt(np.clip(np.diag(XtX_inv @ meat @ XtX_inv), 0, None) * G / max(G - 1, 1))
    names = TICKERS + cols
    return dict(zip(names, beta)), dict(zip(names, se)), len(d), 1 - resid.var() / y.var()


def pval(t):
    from scipy.stats import norm
    return 2 * (1 - norm.cdf(abs(t)))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1, running)
    return adj


def primary_block(df, ycol, base, label, pre="AF"):
    L = [f"{label}  (n = {df.dropna(subset=[ycol]).shape[0]} stock-days, day-clustered SE)"]
    _, _, n0, r2_0 = ols(df, ycol, base)
    L.append(f"  controls only: in-sample R² {r2_0:.4f}")
    rows, ps = [], []
    for a in ARMS:
        b, se, n, r2 = ols(df, ycol, base + [f"{pre}_{a}"])
        tval = b[f"{pre}_{a}"] / se[f"{pre}_{a}"]
        rows.append((a, b[f"{pre}_{a}"], se[f"{pre}_{a}"], tval, r2 - r2_0))
        ps.append(pval(tval))
    adj = holm(np.array(ps))
    L.append(f"  {'arm':8s} {'coef':>7s} {'(se)':>7s} {'t':>6s} {'p':>7s} {'p Holm':>7s} {'ΔR² in-sample':>14s}")
    for (a, c, s, tv, dr2), p, pa in zip(rows, ps, adj):
        L.append(f"  {a:8s} {c:7.4f} ({s:5.4f}) {tv:6.2f} {p:7.3f} {pa:7.3f} {dr2:14.4f}")
    b, se, _, _ = ols(df, ycol, base + [f"{pre}_debate", f"{pre}_single"])
    L.append(f"  debate + single together: debate t = {b[f'{pre}_debate'] / se[f'{pre}_debate']:.2f}, "
             f"single t = {b[f'{pre}_single'] / se[f'{pre}_single']:.2f}")
    return L


def rolling_forecast(df, ycol, base, feat, start_months=4):
    d = df.dropna(subset=[ycol] + base + [feat]).copy()
    d["month"] = d.day.dt.to_period("M")
    months = sorted(d.month.unique())
    preds = []
    for m in months[start_months:]:
        tr, te = d[d.month < m], d[d.month == m]
        if te.empty:
            continue
        for cols, tag in [(base, "base"), (base + [feat], "full")]:
            X = design(tr, cols)
            beta = np.linalg.lstsq(X, tr[ycol].values, rcond=None)[0]
            te = te.assign(**{f"pred_{tag}": design(te, cols) @ beta})
        preds.append(te[["day", ycol, "pred_base", "pred_full"]])
    p = pd.concat(preds)
    y = p[ycol].values
    r2 = lambda yh: 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    gain = (p[ycol] - p.pred_base) ** 2 - (p[ycol] - p.pred_full) ** 2
    by_day = pd.DataFrame({"day": p.day, "g": gain}).groupby("day").g.agg(["sum", "count"])
    rng = np.random.default_rng(0)
    draws = [by_day.iloc[rng.integers(0, len(by_day), len(by_day))].pipe(lambda s: s["sum"].sum() / s["count"].sum())
             for _ in range(1000)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return len(p), r2(p.pred_base.values), r2(p.pred_full.values), gain.mean(), lo, hi


def split_7030(df, ycol, base, feat):
    d = df.dropna(subset=[ycol] + base + [feat])
    tr, te = d[d.split == "train"], d[d.split == "test"]
    out = {}
    for cols, tag in [(base, "base"), (base + [feat], "full")]:
        beta = np.linalg.lstsq(design(tr, cols), tr[ycol].values, rcond=None)[0]
        out[tag] = design(te, cols) @ beta
    y = te[ycol].values
    r2 = lambda yh: 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
    return len(te), r2(out["base"]), r2(out["full"])


# ---------------- run ----------------
BASE_VOL = CTRL
BASE_VOLU = ["lv", "lv_w", "lv_m", "lvol", "lvix", "ln_n", "view_share", "ln_nview", "no_view"]
L = [("DRY RUN — TARGETS SHUFFLED WITHIN TICKER; NOT A RESULT" if args.shuffle else "E11 — REAL RUN"),
     f"model {args.model}: {len(t)} tweets, LLM stance tweets {n_stance} ({n_stance / len(t):.0%}); "
     f"all scored: {complete}",
     f"stock-days {len(P)}; median stance tweets/day {P.n_view.median():.0f}; days with none {int(P.no_view.sum())}",
     "Side agreement on LLM stance tweets: debate vs single "
     f"{(t.loc[t.has_view, 'debate_side'] == t.loc[t.has_view, 'single_side']).mean():.1%}, "
     f"debate vs persona {(t.loc[t.has_view, 'debate_side'] == t.loc[t.has_view, 'persona_side']).mean():.1%}", ""]
L += ["== PRIMARY: full-sample predictive regression, AF (between-tweet disagreement), next-day log volatility"]
L += primary_block(P, "y", BASE_VOL, "y = next-day log volatility") + [""]

L.append("== SECONDARY 1: rolling monthly forecast (fit on all earlier months, first 4 months training only)")
for a in ARMS:
    n, r0, r1, gmean, lo, hi = rolling_forecast(P, "y", BASE_VOL, f"AF_{a}")
    L.append(f"  {a:8s} n {n:4d}  R² base {r0:.4f} → +AF {r1:.4f}  ΔMSE {gmean:+.5f} [{lo:+.5f}, {hi:+.5f}]")
L.append("== SECONDARY 2: first version's 70/30 split")
for a in ARMS:
    n, r0, r1 = split_7030(P, "y", BASE_VOL, f"AF_{a}")
    L.append(f"  {a:8s} test n {n}  R² {r0:.4f} → {r1:.4f}  (Δ {r1 - r0:+.4f})")
L.append("")

L.append("== ROBUSTNESS (full-sample coefficient t-values, next-day log volatility)")
L.append(f"  {'variant':34s} " + " ".join(f"{a:>8s}" for a in ARMS))
variants = [("AF, all days (primary)", P, "AF"), ("AF shrunk, Beta(1,1)", P, "AFs"), ("AF pooled over 3 days", P, "AF3"),
            ("AF, days with >= 5 stance tweets", P[P.n_view >= 5], "AF"), ("AF, without TSLA", P[P.ticker != "TSLA"], "AF")]
for name, df, pre in variants:
    ts = []
    for a in ARMS:
        b, se, _, _ = ols(df, "y", BASE_VOL + [f"{pre}_{a}"])
        ts.append(b[f"{pre}_{a}"] / se[f"{pre}_{a}"])
    L.append(f"  {name:34s} " + " ".join(f"{x:8.2f}" for x in ts))
ts = []
for a in ARMS:
    b, se, _, _ = ols(P, "y", BASE_VOL + [f"B_{a}", f"AF_{a}"])
    ts.append(b[f"AF_{a}"] / se[f"AF_{a}"])
L.append(f"  {'AF, controlling for bullishness B':34s} " + " ".join(f"{x:8.2f}" for x in ts))
ts = []
for a in ["debate", "single", "persona"]:
    b, se, _, _ = ols(P, "y", BASE_VOL + [f"SD_{a}"])
    ts.append(b[f"SD_{a}"] / se[f"SD_{a}"])
L.append(f"  {'std of c (LLM arms)':34s} " + " ".join(f"{x:8.2f}" for x in ts) + "       —")
L.append("  per ticker (AF_debate t):  " + "  ".join(
    f"{tk} {ols(P[P.ticker == tk], 'y', BASE_VOL + ['AF_debate'])[0]['AF_debate'] / ols(P[P.ticker == tk], 'y', BASE_VOL + ['AF_debate'])[1]['AF_debate']:.2f}"
    for tk in TICKERS))
L.append("")

L += ["== SECONDARY MEASURE: log(1 + bearish stance tweets), next-day log volatility"]
L += primary_block(P, "y", BASE_VOL, "y = next-day log volatility", pre="NBEAR") + [""]
L += ["== SECONDARY TARGETS"]
L += primary_block(P, "y_volume", BASE_VOLU, "y = next-day log volume")
L += primary_block(P, "y_vol5", BASE_VOL, "y = mean log volatility over the next 5 days")
text = "\n".join(L)
(OUT / f"e11_{args.model}{SUFFIX}.txt").write_text(text + "\n")
print(text)
