"""Does tweet overlap between retest samples inflate the equinxx stability numbers? (exploratory, 2026-11-18)

The two samples of a retest day are independent 30-tweet draws (each without replacement), so on a day with few
tweets they share many. Recompute the E14 retest (cost_reliability.py, 100 equinxx days, m = 1, 2, 3 samples per
set) on days split by how many tweets the two sets share, and compare with Top Companies (E15, 6,282 days).

    python explore_1118c.py   → results/explore_1118c.txt
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent / "carc"))
import e13_day_run as e13  # noqa: E402
import e14_run as e14  # noqa: E402
import e15_run as e15  # noqa: E402
import pilot_v2 as v2  # noqa: E402

pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
sp = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
rng = np.random.default_rng(0)


def ci(a, b, n_boot=2000):
    a, b = np.asarray(a), np.asarray(b)
    vals = [sp(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    return np.nanpercentile(vals, [2.5, 97.5])


def shared(a, b):
    """share of set A's tweets (with multiplicity) that also appear in set B"""
    ca, cb = collections.Counter(a), collections.Counter(b)
    return sum((ca & cb).values()) / sum(ca.values())


# ---------------- E14 equinxx: same construction as cost_reliability.py ----------------
R13, R14 = e13.run_dir(e13.MODEL), e14.out_dir()
days13 = {r["uid"]: r for r in jl(R13 / "days.jsonl")}
r13 = {r["uid"]: r for r in jl(R13 / "results.jsonl")}
smp = jl(R14 / "samples.jsonl")
sdays = {r["uid"]: r for r in jl(R14 / "e14_days.jsonl")}
rows = []
for uid, d in days13.items():
    if d["set"] == "resample" or f"{d['ticker']}|{d['date']}|resample" in days13:
        q = r13[uid]
        rows.append({"day": f"{d['ticker']}|{d['date']}", "seed": 0 if d["set"] == "main" else 1, "n": d["n"],
                     "tweets": d["tweets"], "deb": pp(q["debate_split_bullfirst"]), "pl": pp(q["plain_split_fwd"])})
for r in smp:
    d = sdays[r["uid"]]
    rows.append({"day": f"{d['ticker']}|{d['date']}", "seed": d["seed"], "n": d["n"], "tweets": d["tweets"],
                 "deb": pp(r["debate_split"]), "pl": pp(r["plain_split"])})
S = pd.DataFrame(rows)
SETS = {1: ([0], [1]), 2: ([0, 2], [1, 4]), 3: ([0, 2, 3], [1, 4, 5])}
tw = {(r.day, r.seed): r.tweets for r in S.itertuples()}
n_day = S.groupby("day").n.first()
ov = pd.DataFrame({m: {d: shared(sum((tw[(d, s)] for s in a), []), sum((tw[(d, s)] for s in b), []))
                       for d in n_day.index} for m, (a, b) in SETS.items()})

L = ["Tweet overlap between retest samples and the equinxx stability numbers (exploratory)", ""]
L.append(f"== E14 equinxx retest days: {len(n_day)} (all > 30 tweets; {sum(d.startswith('TSLA') for d in n_day.index)} TSLA); "
         f"tweets per day median {n_day.median():.0f}, min {n_day.min()}, max {n_day.max()}")
L.append("   share of set A's tweets also in set B (1 vs 1 = two single samples; 3 vs 3 = union of three vs union of three):")
for m in SETS:
    L.append(f"   m = {m}: mean {ov[m].mean():.0%}, median {ov[m].median():.0%}, > 50% on {(ov[m] > .5).sum()} days")
L.append("")

cut = ov[1].median()
groups = {"all 100 days": n_day.index,
          f"low overlap (1 vs 1 overlap ≤ {cut:.0%}, the median)": ov.index[ov[1] <= cut],
          f"high overlap (> {cut:.0%})": ov.index[ov[1] > cut],
          "overlap ≤ 20% (1 vs 1)": ov.index[ov[1] <= .2]}
L.append("   retest Spearman [95% CI], one order per sample (same construction as cost_reliability.txt)")
L.append(f"   {'days':52s}{'n':>4s}{'tweets/day':>11s}  {'m':>2s}  {'overlap':>8s}  {'debate':>20s}  {'no debate':>20s}")
rows = []
for lab, idx in groups.items():
    for m, (a, b) in SETS.items():
        out = {}
        for col in ("deb", "pl"):
            wide = S.pivot(index="day", columns="seed", values=col).loc[idx]
            x, y = wide[a].mean(axis=1), wide[b].mean(axis=1)
            lo, hi = ci(x, y)
            out[col] = (sp(x, y), lo, hi)
        f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
        L.append(f"   {lab if m == 1 else '':52s}{len(idx) if m == 1 else '':>4}"
                 f"{(f'{n_day.loc[idx].median():.0f}' if m == 1 else ''):>11s}  {m:2d}  {ov.loc[idx, m].mean():8.0%}  "
                 f"{f(out['deb']):>20s}  {f(out['pl']):>20s}")
        rows.append({"days": lab, "n days": len(idx), "m": m, "mean overlap": ov.loc[idx, m].mean(),
                     "debate": out["deb"][0], "no debate": out["pl"][0]})
L.append("")

# does a bigger overlap make the two readings closer? (per day, 1 vs 1)
W = {c: S.pivot(index="day", columns="seed", values=c) for c in ("deb", "pl")}
for c, lab in [("deb", "debate"), ("pl", "no debate")]:
    gap = (W[c][0] - W[c][1]).abs()
    L.append(f"   per day, 1 vs 1: Spearman(overlap, |reading A − reading B|) {lab}: {sp(ov[1], gap):+.2f} "
             f"(negative = more shared tweets → closer readings)")
L.append("")

# ---------------- Top Companies for comparison ----------------
d15 = {r["uid"]: r for r in jl(e15.out_dir() / "e15_days.jsonl")}
o15 = [shared(d15[u]["tweets"], d15[u.replace("|v1", "|s2")]["tweets"]) for u in d15
       if u.endswith("|v1") and u.replace("|v1", "|s2") in d15]
L.append(f"== Top Companies (E15, {len(o15):,} days with > 30 tweets): seed 0 vs seed 2 share {np.mean(o15):.0%} of tweets on "
         f"average (median {np.median(o15):.0%}); > 50% on {sum(o > .5 for o in o15)} days. "
         "Its retest (debate 0.53, no debate 0.70) is effectively on independent samples.")
pd.DataFrame(rows).to_csv(OUT / "explore_1118c_overlap.csv", index=False)
(OUT / "explore_1118c.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
