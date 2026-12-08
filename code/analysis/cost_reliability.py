"""Cost vs reliability of the debate and no-debate SPLIT — measurement only, no prices.

What does each measure cost (model calls, tokens) and how stable is it (test–retest Spearman between two independent
tweet samples of the same stock-day)? Compares at matched cost, not only at matched number of samples.

  E14 evaluation days (equinxx, 100 days, mostly TSLA): six tweet samples per day → m = 1, 2, 3 samples per set
  E15 (2015–2019, 6,282 days with > 30 tweets): three tweet samples per day → single-sample retest, matched orders
      seed 0 (bull-first judge / oldest-first) vs seed 2 (same orders); seed 0 (bear-first / newest-first) vs seed 3

Cost of ONE SPLIT reading:  debate = bull + bear + judge (3 calls);  plain = 1 call.  Tokens from Ollama's usage
counts (prompt tokens reported by Ollama can be lower than the true prompt when it reuses a cached prefix).

    python cost_reliability.py      → results/cost_reliability.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "carc"))
import e13_day_run as e13  # noqa: E402
import e14_run as e14  # noqa: E402
import e15_run as e15  # noqa: E402
import pilot_v2 as v2  # noqa: E402

OUT = HERE / "results"
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
rng = np.random.default_rng(0)
sp = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]


def ci(a, b, n_boot=2000):
    a, b = np.asarray(a), np.asarray(b)
    vals = [sp(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n_boot))]
    return np.nanpercentile(vals, [2.5, 97.5])


L = ["COST vs RELIABILITY of SPLIT (measurement only; no prices read)", ""]

# ---------------- token cost per call type (E15 records) ----------------
R15 = e15.out_dir()
v1 = {r["uid"]: r for r in jl(R15 / "v1.jsonl")}
v2r = {r["uid"]: r for r in jl(R15 / "v2.jsonl")}
tok = lambda recs, k: np.mean([sum(r["usage"][k]) for r in recs])
recs = list(v1.values())
c_bull, c_bear = tok(recs, "bull"), tok(recs, "bear")
c_judge = tok(recs, "debate_split_bullfirst")
c_plain = tok(recs, "plain_split_fwd")
L.append("== tokens per call (E15 v1 records, prompt + completion as reported by Ollama)")
L.append(f"  bull case {c_bull:.0f}, bear case {c_bear:.0f}, judge {c_judge:.0f}, plain question {c_plain:.0f}")
deb1, pl1 = c_bull + c_bear + c_judge, c_plain
L.append(f"  one SPLIT reading: debate {deb1:.0f} tokens (3 calls), plain {pl1:.0f} tokens (1 call) "
         f"→ debate costs {deb1 / pl1:.1f}× the tokens of plain")
L.append("")

# ---------------- E15: single-sample retest, matched orders ----------------
rows = []
for uid, q in v1.items():
    tk, d, _ = uid.split("|")
    a2, a3 = v2r.get(f"{tk}|{d}|s2"), v2r.get(f"{tk}|{d}|s3")
    if a2 is None:
        continue
    rows.append({"d0b": pp(q["debate_split_bullfirst"]), "d0r": pp(q["debate_split_bearfirst"]),
                 "p0f": pp(q["plain_split_fwd"]), "p0r": pp(q["plain_split_rev"]),
                 "d2": pp(a2["debate_split"]), "p2": pp(a2["plain_split"]),
                 "d3": pp(a3["debate_split"]), "p3": pp(a3["plain_split"]), "ticker": tk})
E = pd.DataFrame(rows)
L.append(f"== E15: test–retest between two independent 30-tweet samples, same orders ({len(E)} days)")
for lab, a, b in [("debate, bull-first   (seed 0 vs 2)", "d0b", "d2"), ("plain, oldest-first  (seed 0 vs 2)", "p0f", "p2"),
                  ("debate, bear-first   (seed 0 vs 3)", "d0r", "d3"), ("plain, newest-first  (seed 0 vs 3)", "p0r", "p3")]:
    lo, hi = ci(E[a], E[b], 500)
    L.append(f"  {lab}  {sp(E[a], E[b]):.2f} [{lo:.2f}, {hi:.2f}]")
L.append("  by ticker (debate 0v2 / plain 0v2): " + "  ".join(
    f"{tk} {sp(g.d0b, g.d2):.2f}/{sp(g.p0f, g.p2):.2f}" for tk, g in E.groupby("ticker")))
L.append(f"  same sample, two orders: debate {sp(E.d0b, E.d0r):.2f}, plain {sp(E.p0f, E.p0r):.2f}")
# The regressions use ticker fixed effects and the ABNORMAL measure (value − the ticker's trailing 22-day mean), so the
# reliability that matters is within ticker, after that transformation. Each sample series is transformed on its own.
E["date"] = [u.split("|")[1] for u in v1 if f"{u.split('|')[0]}|{u.split('|')[1]}|s2" in v2r]
E = E.sort_values(["ticker", "date"])
abn = lambda c: E[c] - E.groupby("ticker")[c].transform(lambda x: x.shift(1).rolling(22, min_periods=5).mean())
dm = lambda c: E[c] - E.groupby("ticker")[c].transform("mean")
for lab, f in [("within ticker (demeaned)", dm), ("abnormal, as in the regressions", abn)]:
    L.append(f"  {lab}: debate bull-first {sp(f('d0b'), f('d2')):.2f}, bear-first {sp(f('d0r'), f('d3')):.2f}; "
             f"plain oldest-first {sp(f('p0f'), f('p2')):.2f}, newest-first {sp(f('p0r'), f('p3')):.2f}")
sb = lambda r, m: m * r / (1 + (m - 1) * r)
ra = sp(abn("d0b"), abn("d2"))
L.append(f"  Spearman–Brown from the abnormal single-sample debate retest {ra:.2f}: two orders of one sample ≈ v1, "
         f"three samples ≈ {sb(ra, 3):.2f} (v2) — the E15 power analysis assumed 0.58 and 0.83")
L.append(f"  debate vs plain, same sample and order: {sp(E.d0b, E.p0f):.2f}")
L.append("")

# ---------------- E14 evaluation days: m samples per set, cost-matched ----------------
R13, R14 = e13.run_dir(e13.MODEL), e14.out_dir()
days13 = {r["uid"]: r for r in jl(R13 / "days.jsonl")}
r13 = {r["uid"]: r for r in jl(R13 / "results.jsonl")}
smp = jl(R14 / "samples.jsonl")
sdays = {r["uid"]: r for r in jl(R14 / "e14_days.jsonl")}
rows = []
for uid, d in days13.items():
    if d["set"] == "resample" or f"{d['ticker']}|{d['date']}|resample" in days13:
        q = r13[uid]
        rows.append({"day": f"{d['ticker']}|{d['date']}", "seed": 0 if d["set"] == "main" else 1,
                     "deb": pp(q["debate_split_bullfirst"]), "pl": pp(q["plain_split_fwd"])})
for r in smp:
    d = sdays[r["uid"]]
    rows.append({"day": f"{d['ticker']}|{d['date']}", "seed": d["seed"], "deb": pp(r["debate_split"]),
                 "pl": pp(r["plain_split"])})
S = pd.DataFrame(rows)
SETS = {1: ([0], [1]), 2: ([0, 2], [1, 4]), 3: ([0, 2, 3], [1, 4, 5])}
L.append("== E14 evaluation days (equinxx, 100 days, 77 TSLA): one order per sample, m samples per set")
L.append(f"  {'measure':10s} {'m':>2s} {'calls':>6s} {'tokens':>7s}  retest [95% CI]")
table = []
for col, lab, calls1, tok1 in [("deb", "debate", 3, deb1), ("pl", "plain", 1, pl1)]:
    wide = S.pivot(index="day", columns="seed", values=col)
    for m, (a, b) in SETS.items():
        x, y = wide[a].mean(axis=1), wide[b].mean(axis=1)
        lo, hi = ci(x, y)
        table.append((lab, m, calls1 * m, tok1 * m, sp(x, y)))
        L.append(f"  {lab:10s} {m:2d} {calls1 * m:6d} {tok1 * m:7.0f}  {sp(x, y):.2f} [{lo:.2f}, {hi:.2f}]")
L.append("  at matched calls: debate m = 1 (3 calls) vs plain m = 3 (3 calls) → "
         f"{[t[4] for t in table if t[0] == 'debate' and t[1] == 1][0]:.2f} vs "
         f"{[t[4] for t in table if t[0] == 'plain' and t[1] == 3][0]:.2f}")
txt = "\n".join(L)
print(txt)
(OUT / "cost_reliability.txt").write_text(txt + "\n")
