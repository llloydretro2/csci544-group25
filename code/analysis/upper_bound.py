"""Reliability-corrected upper bound (project/topic/2026-10-28-upper-bound-prespec.md).

Not a new hypothesis test: E15 and E11 were analysed once already. This re-expresses their null as "how much could a
version of the same measure with no tweet-sampling noise add?"

  ΔR²_obs  = R²(Z + X) − R²(Z), full sample, in-sample (Z = the original primary controls, X = the measure)
  r₁       = Pearson correlation between two independent readings, each residualised on Z (the part the regression uses)
  r        = r₁ (E15 v1), 3r₁/(1 + 2r₁) (E15 v2), 2r_half/(1 + r_half) (E11, split-half)
  ΔR²_true = ΔR²_obs / r ;  upper bound = 95th percentile over a 2,000-draw trading-day block bootstrap (seed 0),
             re-computing ΔR²_obs and r in every draw; r ≤ 0.05 → ΔR²_true = ∞; > 5% such draws → "not identifiable".

MAIN bound: E15 debate v1 (its controls come from seed 0 only, so seed 2 is independent of them). Secondary: debate v2
(its controls average seeds 0, 2, 3, so r₁ is pushed down and the bound up), plain v1 / v2, E11.
Read-all rule (§6.1, amended 10/28): one-sided permutation test of ΔR²_obs for E15 debate v1, 1,000 within-ticker
shuffles of y (seeds 1–1,000); run the read-all experiment only if p < 0.05. A decision rule, not a re-test of E15 H1.

E15: readings = seed 0 vs seed 2, same orders (debate bull-first, plain oldest-first), each abnormalised as in E15.
     Overlap sensitivity: r also on days with ≥ 300 kept tweets; the reported bound is the larger of the two.
E11: the day's tweets split into two random halves (seed 0); AF per half; days where both halves have a stance tweet.

    python upper_bound.py --shuffle    # pipeline check on targets shuffled within ticker (no real result)
    python upper_bound.py              # the one real run
→ results/upper_bound[_SHUFFLED].txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import panel
from panel import build_panel, design, earnings_flags

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import e13_day_run as e13  # noqa: E402
import pilot_v2 as v2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-14b-instruct-q4_K_M")
ap.add_argument("--shuffle", action="store_true")
ap.add_argument("--n-boot", type=int, default=2000)
args = ap.parse_args()
OUT = HERE / "results"
SUFFIX = "_SHUFFLED" if args.shuffle else ""
N_BOOT, R_MIN, MAX_BAD, MIN_POOL = args.n_boot, 0.05, 0.05, 300
jl = lambda p: pd.DataFrame([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()])
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan


def shuffle_y(P):
    """Same draw as e15_analysis.py / e11_analysis.py: y is the first column they shuffle, from default_rng(0)."""
    rng = np.random.default_rng(0)
    return P.groupby("ticker")["y"].transform(lambda s: s.sample(frac=1, random_state=int(rng.integers(1e9))).values)


# ======================= E15 frame (copied from e15_analysis.py) =======================
E15_TICKERS = ["AAPL", "AMZN", "GOOGL", "MSFT", "TSLA"]
E15_DATA = HERE.parents[1] / "data" / "processed_e15"
RUN15 = CARC / "results" / f"2026-10-21-e15-{args.model}"
r1 = jl(RUN15 / "v1.jsonl").drop_duplicates("uid", keep="last")
r2 = jl(RUN15 / "v2.jsonl").drop_duplicates("uid", keep="last")
rs = jl(RUN15 / "stance.jsonl").drop_duplicates("uid", keep="last")
if set(r1.prompt_hash) != {"68e6378239b605f1"} or set(r2.e14_hash) != {"172f1d919fb472bb"}:
    sys.exit("E15 records do not carry the frozen prompt hashes")

m2 = lambda r, a, b: np.nanmean([pp(r[a]), pp(r[b])])
s1 = pd.DataFrame([{"uid": r.uid,
                    "SPLIT_debate": m2(r._asdict(), "debate_split_bullfirst", "debate_split_bearfirst"),
                    "LEAN_debate": 2 * m2(r._asdict(), "debate_lean_bullfirst", "debate_lean_bearfirst") - 1,
                    "SPLIT_plain": m2(r._asdict(), "plain_split_fwd", "plain_split_rev"),
                    "LEAN_plain": 2 * m2(r._asdict(), "plain_lean_fwd", "plain_lean_rev") - 1,
                    "s0_debate": pp(r.debate_split_bullfirst), "s0_plain": pp(r.plain_split_fwd)}
                   for r in r1.itertuples()])
s1[["ticker", "date"]] = s1.uid.str.split("|", expand=True)[[0, 1]]
s1 = s1.merge(rs.assign(STANCE0=rs.stance.map(pp))[["uid", "STANCE0"]], on="uid", how="left")
x2 = r2.copy()
x2[["ticker", "date"]] = x2.uid.str.split("|", expand=True)[[0, 1]]
for c in ("debate_split", "plain_split", "debate_lean", "plain_lean", "stance"):
    x2["v_" + c] = x2[c].map(pp)
g2 = x2.groupby(["ticker", "date"]).agg(n2=("uid", "size"), d_split=("v_debate_split", "sum"),
                                         p_split=("v_plain_split", "sum"), d_lean=("v_debate_lean", "sum"),
                                         p_lean=("v_plain_lean", "sum"), stance=("v_stance", "sum")).reset_index()
seed2 = x2[x2.uid.str.endswith("|s2")][["ticker", "date", "v_debate_split", "v_plain_split"]].rename(
    columns={"v_debate_split": "s2_debate", "v_plain_split": "s2_plain"})
M = s1.merge(g2, on=["ticker", "date"], how="left").merge(seed2, on=["ticker", "date"], how="left")
M["n2"] = M.n2.fillna(0)
k = 1 + M.n2
M["SPLIT_debate_v2"] = (M.SPLIT_debate + M.d_split.fillna(0)) / k
M["SPLIT_plain_v2"] = (M.SPLIT_plain + M.p_split.fillna(0)) / k
M["LEAN_debate_v2"] = ((M.LEAN_debate + 1) / 2 + M.d_lean.fillna(0)) / k * 2 - 1
M["LEAN_plain_v2"] = ((M.LEAN_plain + 1) / 2 + M.p_lean.fillna(0)) / k * 2 - 1
M["STANCE_v2"] = (M.STANCE0 + M.stance.fillna(0)) / k
M = M.rename(columns={c: c + "_v1" for c in ("SPLIT_debate", "LEAN_debate", "SPLIT_plain", "LEAN_plain")})
M["day"] = pd.to_datetime(M.date)

P15, _ = build_panel(E15_DATA, E15_TICKERS)
P15 = earnings_flags(P15[P15.n_keep >= e13.MIN_TWEETS], E15_DATA)
P15 = P15.merge(M.drop(columns=["uid", "date"]), on=["ticker", "day"], how="left")
P15 = P15.sort_values(["ticker", "day"]).reset_index(drop=True)


def abnormal(df, col):
    prior = df.groupby("ticker")[col].transform(lambda s: s.shift(1).rolling(22, min_periods=5).mean())
    return (df[col] - prior).where(prior.notna(), 0.0).where(df[col].notna())


for v in ("v1", "v2"):
    for a in ("debate", "plain"):
        P15[f"SPLIT_{a}_{v}_abn"] = abnormal(P15, f"SPLIT_{a}_{v}")
        P15[f"ABSLEAN_{a}_{v}"] = P15[f"LEAN_{a}_{v}"].abs()
for s in ("s0", "s2"):
    for a in ("debate", "plain"):
        P15[f"{s}_{a}_abn"] = abnormal(P15, f"{s}_{a}")
for c in [c for c in P15.columns if c.startswith(("SPLIT_", "LEAN_", "ABSLEAN_", "STANCE_"))]:
    P15[c] = (P15[c] - P15[c].mean()) / P15[c].std()
if args.shuffle:
    P15["y"] = shuffle_y(P15)
BASE15 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]


def ctrl15(v, a):
    return BASE15 + [f"LEAN_{a}_{v}", f"ABSLEAN_{a}_{v}"] + (["STANCE_v2"] if v == "v2" else [])


# ======================= E11 frame (copied from e11_analysis.py) =======================
RUN11 = CARC / "results" / f"2026-10-21-full-all-{args.model}"
tw = pd.read_csv(RUN11 / "tweets.csv")
t = tw.merge(jl(RUN11 / "phase1.jsonl"), on="tid", how="left").merge(jl(RUN11 / "phase2.jsonl"), on="tid", how="left")
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
if not (t.view.notna().all() and t.debate.notna().sum() == t.has_view.sum()):
    sys.exit("E11 run is not fully scored")
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
for a in ("debate", "single"):
    c = t[f"c_{a}"].where(t.has_view)
    t[f"{a}_side"] = np.select([c > .5, c < .5], [1, -1], 0)
t = t.sort_values("tid").reset_index(drop=True)
rng = np.random.default_rng(0)                    # split-half: random halves within each stock-day
t["half"] = 0
for _, idx in t.groupby(["ticker", "trading_day"]).indices.items():
    perm = rng.permutation(idx)
    t.loc[perm[len(perm) // 2:], "half"] = 1


def af_counts(g, col):
    nb = g[col].apply(lambda s: (s == 1).sum())
    ne = g[col].apply(lambda s: (s == -1).sum())
    return np.sqrt(1 - ((nb - ne) / (nb + ne).replace(0, np.nan)) ** 2)


g = t.groupby(["ticker", "trading_day"])
day = pd.DataFrame({"n_view": g.has_view.sum(), "view_share": g.has_view.mean()})
for a in ("debate", "single"):
    day[f"AF_{a}"] = af_counts(g, f"{a}_side")
    for h in (0, 1):
        day[f"h{h}_{a}"] = af_counts(t[t.half == h].groupby(["ticker", "trading_day"]), f"{a}_side")
day = day.reset_index()
day["day"] = pd.to_datetime(day.trading_day)
P11, _ = build_panel()
P11 = P11.merge(day.drop(columns=["trading_day"]), on=["ticker", "day"], how="left")
P11 = P11[P11.text_ok].copy().reset_index(drop=True)
P11["ln_nview"] = np.log1p(P11.n_view.fillna(0))
P11["view_share"] = P11.view_share.fillna(0)
P11["no_view"] = (P11.n_view.fillna(0) == 0).astype(float)
for a in ("debate", "single"):
    c = f"AF_{a}"
    P11[c] = P11[c].fillna(P11[c].mean())
    P11[c] = (P11[c] - P11[c].mean()) / P11[c].std()
if args.shuffle:
    P11["y"] = shuffle_y(P11)
CTRL11 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "view_share", "ln_nview", "no_view"]


# ======================= the bound =======================
def resid(df, zcols, tickers, ycols):
    """Residuals of each column in ycols on ticker FE + zcols (one least-squares solve)."""
    X = design(df, zcols, tickers)
    Y = df[ycols].values
    return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]


class Bound:
    """ΔR²_obs on the regression sample, r₁ on the reliability sample(s), both re-drawn by trading day."""

    def __init__(self, name, frame, zcols, xcol, sa, sb, tickers, to_r, rel_masks):
        self.name, self.z, self.x, self.sa, self.sb, self.tk, self.to_r = name, zcols, xcol, sa, sb, tickers, to_r
        self.reg = frame.dropna(subset=["y"] + zcols + [xcol]).reset_index(drop=True)
        base = frame.dropna(subset=zcols + [sa, sb])
        self.rel = {k: base[m(base)].reset_index(drop=True) for k, m in rel_masks.items()}

    def point(self, reg, rels):
        e = resid(reg, self.z, self.tk, ["y", self.x])
        sst = np.sum((reg.y.values - reg.y.mean()) ** 2)
        dr2 = (e[:, 0] @ e[:, 1]) ** 2 / (e[:, 1] @ e[:, 1]) / sst
        out = {"dr2": dr2}
        for k, rel in rels.items():
            ee = resid(rel, self.z, self.tk, [self.sa, self.sb])
            out[f"r1_{k}"] = np.corrcoef(ee[:, 0], ee[:, 1])[0, 1]
            out[f"r_{k}"] = self.to_r(out[f"r1_{k}"])
            out[f"true_{k}"] = dr2 / out[f"r_{k}"] if out[f"r_{k}"] > R_MIN else np.inf
        return out

    def run(self):
        days = np.sort(self.reg.day.unique())
        ix = lambda df: {d: np.flatnonzero(df.day.values == d) for d in days}
        reg_ix = ix(self.reg)
        rel_ix = {k: ix(rel) for k, rel in self.rel.items()}
        est = self.point(self.reg, self.rel)
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(N_BOOT):
            pick = days[rng.integers(0, len(days), len(days))]
            reg = self.reg.iloc[np.concatenate([reg_ix[d] for d in pick])]
            rels = {k: rel.iloc[np.concatenate([rel_ix[k][d] for d in pick])] for k, rel in self.rel.items()}
            draws.append(self.point(reg, rels))
        return est, pd.DataFrame(draws)


MAIN = "E15 debate v1"
sb = lambda m: (lambda r: m * r / (1 + (m - 1) * r))
ALL = lambda d: np.ones(len(d), bool)
BIG = lambda d: (d.n_keep >= MIN_POOL).values
bounds = [Bound(f"E15 {a} {v}", P15, ctrl15(v, a), f"SPLIT_{a}_{v}_abn", f"s0_{a}_abn", f"s2_{a}_abn",
                E15_TICKERS, sb(1 if v == "v1" else 3), {"all": ALL, "ge300": BIG})
          for a in ("debate", "plain") for v in ("v1", "v2")]
bounds += [Bound(f"E11 AF_{a}", P11, CTRL11, f"AF_{a}", f"h0_{a}", f"h1_{a}", panel.TICKERS, sb(2), {"all": ALL})
           for a in ("debate", "single")]

pct = lambda s, q: np.percentile(s, q)
L = [("DRY RUN — TARGETS SHUFFLED WITHIN TICKER; NOT A RESULT" if args.shuffle else "UPPER BOUND — REAL RUN"),
     f"E15 run {RUN15.name} ({len(P15)} stock-days); E11 run {RUN11.name} ({len(P11)} stock-days); "
     f"{N_BOOT} trading-day block-bootstrap draws (seed 0); r ≤ {R_MIN} → ΔR²_true = ∞; "
     f"> {MAX_BAD:.0%} such draws → not identifiable", "",
     "ΔR²_true = ΔR²_obs / r.  r₁ = retest of one reading after removing the controls; r = reliability of the version "
     "in the regression.", "E15 'ge300' = reliability on days with ≥ 300 kept tweets (sample overlap ≤ 10%); "
     "reported bound = the larger of 'all' and 'ge300'.", ""]
summary = {}
for b in bounds:
    est, D = b.run()
    L.append(f"== {b.name}{'  [MAIN]' if b.name == MAIN else '  [secondary]'}: X = {b.x}; readings {b.sa} vs {b.sb}")
    L.append(f"  regression n {len(b.reg)}; ΔR²_obs {est['dr2']:.5f}  [95% CI {pct(D.dr2, 2.5):.5f}, {pct(D.dr2, 97.5):.5f}]")
    ubs = []
    for kk, rel in b.rel.items():
        bad = np.mean(~np.isfinite(D[f"true_{kk}"]))
        ub = pct(D[f"true_{kk}"], 95) if bad <= MAX_BAD else np.nan
        ubs.append(ub)
        L.append(f"  [{kk:5s}] reliability n {len(rel)}: r₁ {est[f'r1_{kk}']:.3f} [{pct(D[f'r1_{kk}'], 2.5):.3f}, "
                 f"{pct(D[f'r1_{kk}'], 97.5):.3f}]  r {est[f'r_{kk}']:.3f} [{pct(D[f'r_{kk}'], 2.5):.3f}, "
                 f"{pct(D[f'r_{kk}'], 97.5):.3f}]  ΔR²_true {est[f'true_{kk}']:.5f}  "
                 f"upper 95% {'not identifiable' if np.isnan(ub) else f'{ub:.5f}'}  (r ≤ {R_MIN}: {bad:.1%} of draws)")
    final = np.nan if any(np.isnan(u) for u in ubs) else max(ubs)
    summary[b.name] = (final, est)
    L.append(f"  → reported upper bound: {'not identifiable' if np.isnan(final) else f'{final:.5f}'}")
    L.append("")

# yardsticks: each control dropped last from the E15 debate regressions
L.append("== yardstick: ΔR² of a control added last to the same E15 regression (control + debate SPLIT in the model)")
for v in ("v1", "v2"):
    cols = ctrl15(v, "debate") + [f"SPLIT_debate_{v}_abn"]
    d = P15.dropna(subset=["y"] + cols)
    r2 = lambda cs: 1 - np.var(resid(d, cs, E15_TICKERS, ["y"])[:, 0]) / np.var(d.y.values)
    full = r2(cols)
    L.append(f"  {v}: log(1 + tweets) {full - r2([c for c in cols if c != 'ln_n']):.5f}   "
             f"log VIX {full - r2([c for c in cols if c != 'lvix']):.5f}")
L.append("")

# what more tweet samples could buy (main measure)
ub, est = summary[MAIN]
L.append("== reading m single-order 30-tweet samples per day (E15 debate, v1 controls): observable ΔR² = upper bound × r_m, "
         "r_m from r₁ ('all') by Spearman–Brown")
L.append(f"  upper bound used: {ub:.5f} ({MAIN}); r₁ {est['r1_all']:.3f}")
for m in (1, 3, 10, 13):
    rm = sb(m)(est["r1_all"])
    L.append(f"  m = {m:2d}: r_m {rm:.3f}  observable ΔR² ≤ {ub * rm:.5f}" + ("   ← about all of a day's tweets (402 / 30)" if m == 13 else ""))
L.append(f"  m =  ∞: r_m 1.000  observable ΔR² ≤ {ub:.5f}")
L.append("")

# §6.1 permutation rule (main measure)
b = next(x for x in bounds if x.name == MAIN)
X = design(b.reg, b.z, b.tk)
Q = np.linalg.qr(X)[0]
proj = lambda v: v - Q @ (Q.T @ v)
ex = proj(b.reg[b.x].values)
yv = b.reg.y.values
sst = np.sum((yv - yv.mean()) ** 2)
dr2_of = lambda yy: (proj(yy) @ ex) ** 2 / (ex @ ex) / sst
obs = dr2_of(yv)
groups = list(b.reg.groupby("ticker").indices.values())
null = []
for k in range(1, 1001):
    rng = np.random.default_rng(k)
    yy = yv.copy()
    for idx in groups:
        yy[idx] = yv[rng.permutation(idx)]
    null.append(dr2_of(yy))
null = np.array(null)
p_perm = (1 + np.sum(null >= obs)) / (1 + len(null))
L.append(f"== §6.1 read-all rule: permutation test of ΔR²_obs, {MAIN} (1,000 within-ticker shuffles of y, seeds 1–1,000)")
L.append(f"  ΔR²_obs {obs:.5f}; null 50th / 95th / 99th percentile {np.percentile(null, 50):.5f} / "
         f"{np.percentile(null, 95):.5f} / {np.percentile(null, 99):.5f}; one-sided p {p_perm:.3f}")
L.append(f"  → read-all experiment: {'run it (p < 0.05)' if p_perm < 0.05 else 'drop it (p ≥ 0.05)'}  "
         "[a decision rule only; not a re-test of E15 H1]")

text = "\n".join(L)
(OUT / f"upper_bound{SUFFIX}.txt").write_text(text + "\n")
print(text)
