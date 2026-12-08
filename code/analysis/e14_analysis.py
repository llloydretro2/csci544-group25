"""E14: choose the second-version measurement (v2) by reliability alone (project/topic/2026-10-21-e14-prespec.md §3).

Measurement only — this script reads no price or volatility file.

Per tweet sample, scores on 0–1 (LEAN as 2·x − 1):
  seed 0 / seed 1   E13's v1 records ("main" / "resample"): SPLIT and LEAN = mean of the two orders; STANCE from
                    stance.jsonl
  seeds 2–5         samples.jsonl: one judge order, one plain order, STANCE
v2 with m samples = equal-weight mean of the samples in the set:
  m = 1   A {0}        B {1}
  m = 2   A {0, 2}     B {1, 4}
  m = 3   A {0, 2, 3}  B {1, 4, 5}
Rule: the smallest m in {2, 3} whose debate-SPLIT A–B Spearman >= 0.75, on all 100 days AND on the days with >= 100
tweets; otherwise m = 3.

    python e14_analysis.py                  → results/e14_<model>.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CARC = HERE.parent / "carc"
sys.path.insert(0, str(CARC))
import e13_day_run as e13  # noqa: E402
import e14_run as e14  # noqa: E402
import pilot_v2 as v2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-14b-instruct-q4_K_M")
ap.add_argument("--e13run", default=None)
ap.add_argument("--e14run", default=None)
args = ap.parse_args()
E13RUN = Path(args.e13run) if args.e13run else e13.run_dir(e13.MODEL)
E14RUN = Path(args.e14run) if args.e14run else e14.out_dir()
OUT = HERE / "results"
THRESH, BIG, N_BOOT = 0.75, 100, 2000

jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
days = {r["uid"]: r for r in jl(E13RUN / "days.jsonl")}
v1 = {r["uid"]: r for r in jl(E13RUN / "results.jsonl")}
smp = jl(E14RUN / "samples.jsonl")
stc = {r["uid"]: r for r in jl(E14RUN / "stance.jsonl")}
sdays = {r["uid"]: r for r in jl(E14RUN / "e14_days.jsonl")}
hashes = {r["e14_hash"] for r in smp} | {r["e14_hash"] for r in stc.values()}
if hashes != {e14.E14_HASH}:
    sys.exit(f"E14 results come from prompt versions {hashes}, expected {e14.E14_HASH}")
if len(smp) != len(sdays) or len(stc) != 200:
    sys.exit(f"incomplete: samples {len(smp)}/{len(sdays)}, stance {len(stc)}/200")

# ---------------- one row per (day, seed) ----------------
rows = []
for uid, r in v1.items():
    d = days[uid]
    if d["set"] == "main" and f"{d['ticker']}|{d['date']}|resample" not in days:
        continue
    seed = 0 if d["set"] == "main" else 1
    rows.append({"ticker": d["ticker"], "date": d["date"], "n": d["n"], "seed": seed,
                 "SPLIT_debate": np.nanmean([pp(r["debate_split_bullfirst"]), pp(r["debate_split_bearfirst"])]),
                 "SPLIT_plain": np.nanmean([pp(r["plain_split_fwd"]), pp(r["plain_split_rev"])]),
                 "LEAN_debate": 2 * np.nanmean([pp(r["debate_lean_bullfirst"]), pp(r["debate_lean_bearfirst"])]) - 1,
                 "LEAN_plain": 2 * np.nanmean([pp(r["plain_lean_fwd"]), pp(r["plain_lean_rev"])]) - 1,
                 "STANCE": pp(stc[uid]["stance"]),
                 "SPLIT_debate_1order": pp(r["debate_split_bullfirst"]),
                 "SPLIT_plain_1order": pp(r["plain_split_fwd"])})
for r in smp:
    d = sdays[r["uid"]]
    rows.append({"ticker": d["ticker"], "date": d["date"], "n": d["n"], "seed": d["seed"],
                 "SPLIT_debate": pp(r["debate_split"]), "SPLIT_plain": pp(r["plain_split"]),
                 "LEAN_debate": 2 * pp(r["debate_lean"]) - 1, "LEAN_plain": 2 * pp(r["plain_lean"]) - 1,
                 "STANCE": pp(r["stance"])})
S = pd.DataFrame(rows)
S["day"] = S.ticker + "|" + S.date
if S.groupby("day").seed.nunique().min() != 6:
    sys.exit("some evaluation day is missing a seed")
MEAS = ["SPLIT_debate", "SPLIT_plain", "LEAN_debate", "LEAN_plain", "STANCE"]
SETS = {1: ([0], [1]), 2: ([0, 2], [1, 4]), 3: ([0, 2, 3], [1, 4, 5])}
rng = np.random.default_rng(0)


def ab(m, col):
    a, b = SETS[m]
    wide = S.pivot(index="day", columns="seed", values=col)
    return wide[a].mean(axis=1), wide[b].mean(axis=1)


def rel(x, y, idx):
    x, y = x.loc[idx].values, y.loc[idx].values
    r = spearmanr(x, y, nan_policy="omit")[0]
    boot = [spearmanr(x[i], y[i], nan_policy="omit")[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(N_BOOT))]
    return r, *np.nanpercentile(boot, [2.5, 97.5])


n_by_day = S.groupby("day").n.first()
ALL, BIGD = n_by_day.index, n_by_day.index[n_by_day >= BIG]
L = [f"E14 — v2 MEASUREMENT CHOICE (no prices read). E14 hash {e14.E14_HASH}; v1 hash {e13.PROMPT_HASH}",
     f"evaluation days {len(ALL)} (tweets: median {n_by_day.median():.0f}, >= {BIG}: {len(BIGD)}); "
     f"tickers {S[S.seed == 0].ticker.value_counts().to_dict()}", ""]

L.append("== A–B test–retest Spearman (95% bootstrap interval over days)")
res = {}
for scope, idx in [("all days", ALL), (f">= {BIG} tweets", BIGD)]:
    L.append(f"  -- {scope} (n {len(idx)})")
    L.append(f"  {'measure':14s} " + "  ".join(f"{'m = ' + str(m):>22s}" for m in SETS))
    for col in MEAS:
        cells = []
        for m in SETS:
            r, lo, hi = rel(*ab(m, col), idx)
            res[(scope, col, m)] = r
            cells.append(f"{r:5.2f} [{lo:5.2f}, {hi:5.2f}]")
        L.append(f"  {col:14s} " + "  ".join(f"{c:>22s}" for c in cells))
L.append("")

ok = {m: res[("all days", "SPLIT_debate", m)] >= THRESH and res[(f">= {BIG} tweets", "SPLIT_debate", m)] >= THRESH
      for m in (2, 3)}
m_star = 2 if ok[2] else 3
L.append(f"== RULE: debate SPLIT >= {THRESH} on all days and on >= {BIG}-tweet days → "
         f"m = 2 {'passes' if ok[2] else 'fails'}, m = 3 {'passes' if ok[3] else 'fails'}  ⇒  **v2 uses m = {m_star}**")
L.append("")

L.append("== descriptive")
w = S[S.seed.isin([0, 1])]
one = {c: w.pivot(index="day", columns="seed", values=f"{c}_1order") for c in ("SPLIT_debate", "SPLIT_plain")}
L.append("  one order instead of two (seed 0 vs seed 1): debate SPLIT "
         f"{spearmanr(one['SPLIT_debate'][0], one['SPLIT_debate'][1])[0]:.2f} (two orders {res[('all days', 'SPLIT_debate', 1)]:.2f}); "
         f"plain {spearmanr(one['SPLIT_plain'][0], one['SPLIT_plain'][1])[0]:.2f} (two orders {res[('all days', 'SPLIT_plain', 1)]:.2f})")
for m in (1, m_star):
    a, _ = ab(m, "STANCE")
    sa, _ = ab(m, "SPLIT_debate")
    la, _ = ab(m, "LEAN_debate")
    L.append(f"  m = {m}: STANCE vs debate SPLIT {spearmanr(a, sa)[0]:.2f}; STANCE vs |LEAN| {spearmanr(a, la.abs())[0]:.2f}; "
             f"STANCE median {a.median():.2f} (range {a.min():.2f}–{a.max():.2f})")
p7 = E14RUN / "v1_7b.jsonl"
if p7.exists():
    r7 = {r["uid"]: r for r in jl(p7)}
    rows7 = []
    for uid, r in r7.items():
        q = v1[uid]
        f = lambda rec, k1, k2: np.nanmean([pp(rec[k1]), pp(rec[k2])])
        rows7.append({"uid": uid, "set": days[uid]["set"], "day": "|".join(uid.split("|")[:2]),
                      "s14": f(q, "debate_split_bullfirst", "debate_split_bearfirst"),
                      "s7": f(r, "debate_split_bullfirst", "debate_split_bearfirst"),
                      "p14": f(q, "plain_split_fwd", "plain_split_rev"), "p7": f(r, "plain_split_fwd", "plain_split_rev"),
                      "l14": f(q, "debate_lean_bullfirst", "debate_lean_bearfirst"),
                      "l7": f(r, "debate_lean_bullfirst", "debate_lean_bearfirst")})
    T = pd.DataFrame(rows7)
    L.append(f"  7B vs 14B on the same {len(T)} records: debate SPLIT {spearmanr(T.s7, T.s14, nan_policy='omit')[0]:.2f}, "
             f"plain SPLIT {spearmanr(T.p7, T.p14, nan_policy='omit')[0]:.2f}, debate LEAN {spearmanr(T.l7, T.l14, nan_policy='omit')[0]:.2f}")
    w7 = T.pivot(index="day", columns="set", values="s7")
    L.append(f"  7B test–retest (seed 0 vs 1), debate SPLIT {spearmanr(w7['main'], w7['resample'], nan_policy='omit')[0]:.2f} "
             f"(14B {res[('all days', 'SPLIT_debate', 1)]:.2f}); 7B parse failures "
             f"{sum(pd.isna(pp(r[k])) for r in r7.values() for k in e13.NUMERIC)}")
fails = {c: int(S[c].isna().sum()) for c in MEAS}
L.append(f"  parse failures by measure (over {len(S)} samples): {fails}")
L.append(f"  STANCE parse failure rate {S.STANCE.isna().mean():.1%} (rule: reword and rerun if > 2%)")

txt = "\n".join(L)
print(txt)
(OUT / f"e14_{args.model}.txt").write_text(txt + "\n")
