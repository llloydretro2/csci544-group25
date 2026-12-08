"""E17 analysis: self-critique in one prompt vs debate vs no debate (pre-spec: topic/2026-11-23-final-additions-prespec.md §A).

Measurement only, no prices. Every comparison is on the same 30-tweet samples (E16's 200 Top Companies days × 6 seeds).
Readings per sample (one tweet / argument order each, as in explore_1118b):
  debate       E15 v1 bull-first judge (seed 0), E15 v2 (seeds 2, 3), 11-18 extra run (seeds 4–6)
  no debate    the same sources' no-debate answers (seed 0 oldest-first)
  selfdebate   E17, one call
  critique     E17, one call that revises the no-debate answers above
Sections (decision rules in the pre-spec):
  1 parse / length   2 stability: seed 0 vs 2 (primary) and {0,2,3} vs {4,5,6}   3 cost per reading
  4 agreement and how much critique revises   5 concession (does selfdebate copy debate's "one side gives up")
  6 the 40 H2c days vs the three raters (descriptive only: ICC(2,3) 0.35 < 0.50)

    python e17_analysis.py          → results/e17_qwen2.5-14b-instruct-q4_K_M.txt
    python e17_analysis.py --fake   → results/e17_..._FAKE.txt (pipeline test on made-up replies)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CARC = HERE.parent / "carc"
ANN = HERE.parents[1] / "annotation"
sys.path.insert(0, str(CARC))
import e15_run as e15  # noqa: E402
import e17_run as e17  # noqa: E402
import extra_1118_run as ex  # noqa: E402
import pilot_v2 as v2  # noqa: E402
from e13_pilot_check import CONCEDE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true")
ap.add_argument("--allow-partial", action="store_true")
args = ap.parse_args()
MODEL = "qwen2.5-14b-instruct-q4_K_M"
SUF = "_FAKE" if args.fake else ""
jl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
rho = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
rng = np.random.default_rng(0)
ARMS = ["debate", "no debate", "selfdebate", "critique"]
SEEDS = list(e17.SEEDS_PRIMARY + e17.SEEDS_SECONDARY)

days = jl(e17.out_dir() / "e17_days.jsonl")
res = {r["uid"]: r for r in jl(e17.out_dir(fake=args.fake) / "e17.jsonl")}
if {r["e17_hash"] for r in res.values()} != {e17.E17_HASH}:
    sys.exit(f"results hold prompt versions {({r['e17_hash'] for r in res.values()})}, expected {e17.E17_HASH}")
if len(res) < len(days) and not args.allow_partial:
    sys.exit(f"incomplete: {len(res)} / {len(days)} samples scored (use --allow-partial for a progress look)")
v1 = {r["uid"]: r for r in jl(e15.out_dir() / "v1.jsonl")}
v2r = {r["uid"]: r for r in jl(e15.out_dir() / "v2.jsonl")}
sx = {r["uid"]: r for r in jl(ex.out_dir() / "samples.jsonl")}

rows = []
for d in days:
    tk, dt, s = d["ticker"], d["date"], d["seed"]
    if s == 0:
        q = v1[f"{tk}|{dt}|v1"]
        deb, pl, dl, pll = q["debate_split_bullfirst"], q["plain_split_fwd"], q["debate_lean_bullfirst"], q["plain_lean_fwd"]
        u = q["usage"]
        cost_deb = sum(sum(u[k]) for k in ("bull", "bear", "debate_split_bullfirst", "debate_lean_bullfirst"))
        cost_pl = sum(sum(u[k]) for k in ("plain_split_fwd", "plain_lean_fwd"))
    else:
        q = v2r[f"{tk}|{dt}|s{s}"] if s in (2, 3) else sx[f"{tk}|{dt}|s{s}"]
        deb, pl, dl, pll = q["debate_split"], q["plain_split"], q["debate_lean"], q["plain_lean"]
        u = q["usage"]
        cost_deb = sum(sum(u[k]) for k in ("bull", "bear", "debate_split", "debate_lean"))
        cost_pl = sum(sum(u[k]) for k in ("plain_split", "plain_lean"))
    row = {"day": f"{tk}|{dt}", "ticker": tk, "seed": s, "stratum": d["stratum"],
           "split debate": pp(deb), "split no debate": pp(pl), "lean debate": pp(dl), "lean no debate": pp(pll),
           "cost debate": cost_deb, "cost no debate": cost_pl,
           "deb concede": bool(CONCEDE.search(q["bull"])) or bool(CONCEDE.search(q["bear"]))}
    r = res.get(d["uid"])
    if r:
        for arm in ("selfdebate", "critique"):
            sp, le = e17.parse(r[arm])
            row[f"split {arm}"], row[f"lean {arm}"] = sp, le
            row[f"cost {arm}"] = sum(r["usage"][arm])
            row[f"len {arm}"] = r["usage"][arm][1]
        row["cost critique"] += cost_pl                       # critique needs the first answers too
        try:
            j = json.loads(r["selfdebate"])
            row["sd concede"] = bool(CONCEDE.search(j.get("bull", ""))) or bool(CONCEDE.search(j.get("bear", "")))
        except (json.JSONDecodeError, AttributeError):
            row["sd concede"] = np.nan
    rows.append(row)
D = pd.DataFrame(rows)
for arm in ("selfdebate", "critique"):
    for c in (f"split {arm}", f"lean {arm}", f"cost {arm}", f"len {arm}"):
        if c not in D:
            D[c] = np.nan

L = [f"E17 — self-critique in one prompt (measurement only){' — FAKE REPLIES, PIPELINE TEST' if args.fake else ''}",
     f"E17 hash {e17.E17_HASH}; {len(res)} / {len(days)} samples scored; {D.day.nunique()} days", ""]

# 1 parse / length
L.append("== 1. parse failures and reply length")
for arm, tok in [("selfdebate", e17.TOK_SD), ("critique", e17.TOK_CR)]:
    n = D[f"len {arm}"].notna().sum()
    L.append(f"   {arm:11s} split missing {D.loc[D[f'len {arm}'].notna(), f'split {arm}'].isna().sum()}, "
             f"lean missing {D.loc[D[f'len {arm}'].notna(), f'lean {arm}'].isna().sum()} of {n}; completion tokens "
             f"median {D[f'len {arm}'].median():.0f}, hit the {tok}-token cap {(D[f'len {arm}'] >= tok).sum()}")
L.append("")


# 2 stability
def wide(col):
    return D.pivot(index="day", columns="seed", values=col)


def boot(fn, idx, n=2000):
    vals = [fn(idx[rng.integers(0, len(idx), len(idx))]) for _ in range(n)]
    return np.nanpercentile(vals, [2.5, 97.5])


def retest(q, A, B):
    """Spearman between mean of seeds A and mean of seeds B, per arm; paired bootstrap over days."""
    W = {a: wide(f"{q} {a}") for a in ARMS}
    days_ok = W["selfdebate"].index[W["selfdebate"][A + B].notna().all(1) & W["critique"][A + B].notna().all(1)]
    X = {a: (W[a].loc[days_ok, A].mean(1).values, W[a].loc[days_ok, B].mean(1).values) for a in ARMS}
    idx = np.arange(len(days_ok))
    r = {a: rho(*X[a]) for a in ARMS}
    ci = {a: boot(lambda i, a=a: rho(X[a][0][i], X[a][1][i]), idx) for a in ARMS}
    diff = {}
    for a, b in [("selfdebate", "debate"), ("selfdebate", "no debate"), ("critique", "no debate"), ("critique", "debate")]:
        lo, hi = boot(lambda i: rho(X[a][0][i], X[a][1][i]) - rho(X[b][0][i], X[b][1][i]), idx)
        diff[(a, b)] = (r[a] - r[b], lo, hi)
    return len(days_ok), r, ci, diff


verdict = lambda d: "higher" if d[1] > 0 else "lower" if d[2] < 0 else "cannot tell"
L.append("== 2. test–retest stability (Spearman across days; 95% CI = bootstrap over days, 2,000 draws)")
for q in ("split", "lean"):
    for lab, A, B in [("PRIMARY seed 0 vs seed 2", [0], [2]), ("3 vs 3: {0,2,3} vs {4,5,6}", [0, 2, 3], [4, 5, 6])]:
        n, r, ci, diff = retest(q, A, B)
        if n < 10:
            L.append(f"   {q.upper()} {lab}: only {n} complete days, skipped")
            continue
        L.append(f"   {q.upper()} {lab}  ({n} days)")
        for a in ARMS:
            L.append(f"     {a:11s} {r[a]:5.2f} [{ci[a][0]:.2f}, {ci[a][1]:.2f}]")
        for (a, b), dd in diff.items():
            L.append(f"     {a} − {b}: {dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}] → {a} {verdict(dd)}")
L.append("")

# 3 cost
L.append("== 3. tokens per reading (prompt + completion, SPLIT and LEAN together; mean over scored samples)")
ok = D["cost selfdebate"].notna()
for a in ARMS:
    L.append(f"   {a:11s} {D.loc[ok, f'cost {a}'].mean():8,.0f}   calls {dict(debate=4, **{'no debate': 2}, selfdebate=1, critique=3)[a]}"
             f"   ×{D.loc[ok, f'cost {a}'].mean() / D.loc[ok, 'cost no debate'].mean():.1f} of no debate")
L.append("")

# 4 agreement / revision
L.append("== 4. agreement between arms (seed 0 readings, Spearman across days) and how much critique revises")
S0 = D[D.seed == 0].set_index("day")
for a, b in [("selfdebate", "debate"), ("selfdebate", "no debate"), ("critique", "no debate"), ("critique", "debate"),
             ("debate", "no debate")]:
    L.append(f"   SPLIT {a} vs {b}: {rho(S0[f'split {a}'], S0[f'split {b}']):.2f}")
ch = (D["split critique"] - D["split no debate"]).dropna()
L.append(f"   critique changed SPLIT on {(ch.abs() > 0).mean():.0%} of {len(ch)} samples; mean change {ch.mean():+.3f}, "
         f"mean |change| {ch.abs().mean():.3f}; lowered {(ch < 0).mean():.0%}, raised {(ch > 0).mean():.0%}")
L.append(f"   mean SPLIT: " + ", ".join(f"{a} {D[f'split {a}'].mean():.3f}" for a in ARMS))
L.append("")

# 5 concession
L.append("== 5. concession: SPLIT when a side says the tweets give it little or no support (CONCEDE regex)")
for a, c in [("debate", "deb concede"), ("selfdebate", "sd concede")]:
    m = D[c].notna() & D[f"split {a}"].notna() & D["split selfdebate"].notna()
    k = D.loc[m, c].astype(bool)
    L.append(f"   {a:11s} concedes on {k.mean():.0%} of {m.sum()} samples; mean SPLIT {D.loc[m][k][f'split {a}'].mean():.3f} "
             f"when a side concedes vs {D.loc[m][~k][f'split {a}'].mean():.3f} when not")
L.append("")

# 6 H2c days
L.append("== 6. the 40 H2c days (seed 0 = the tweets the raters read); DESCRIPTIVE ONLY (ICC(2,3) 0.35 < 0.50)")
H2 = ANN / "2026-10-23-h2c-40"
hkey = pd.read_csv(H2 / "key.csv")
hkey["day"] = hkey.ticker + "|" + hkey.date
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
H = R.groupby("day_no").divided.mean().rename("human")
Hd = hkey.set_index("day_no").join(H).set_index("day")[["stratum", "ticker", "human"]].join(S0[[f"split {a}" for a in ARMS]])
for lab, sub in [("all 40", Hd), ("differ 20", Hd[Hd.stratum == "h2c_differ"]), ("random 20", Hd[Hd.stratum == "h2c_random"]),
                 ("all, no TSLA", Hd[Hd.ticker != "TSLA"])]:
    sub = sub.dropna(subset=["split selfdebate"])
    if len(sub) < 3:
        L.append(f"   {lab}: {len(sub)} scored days, skipped")
        continue
    L.append(f"   {lab} (n {len(sub)}): " + "; ".join(
        f"{a} MAE {(sub[f'split {a}'] - sub.human).abs().mean():.3f} ρ {rho(sub[f'split {a}'], sub.human):.2f}" for a in ARMS))
L.append("   (rater-to-rater MAE 0.27–0.37, ρ −0.05–0.35: results/explore_1118b.txt)")

D.to_csv(OUT / f"e17_{MODEL}_samples{SUF}.csv", index=False)
(OUT / f"e17_{MODEL}{SUF}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
