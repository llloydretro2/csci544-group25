"""E16 (debate ablation) and H2c (human ratings) — measurement only, no prices (project/topic/2026-10-23-e16-prespec.md).

Per (day, tweet sample), SPLIT on 0–1 for five judge variants, all on the same tweets and the same E15 arguments:
  both      E15: seed 0 = v1 record, bull-first judge; seed 2 = v2 record (bull-first)
  plain     E15: seed 0 = v1 record, oldest-first; seed 2 = v2 record (oldest-first)
  bearonly, bullonly, argsonly   E16
Reported (pre-specified §3): ① test–retest (seed 0 vs seed 2) and its difference from `both`; ② agreement with `both`;
③ mean SPLIT when the bear concedes vs not; ⑤ agreement with the H2c human ratings, when H2C_*.xlsx files exist.

    python e16_analysis.py                    → results/e16_<model>.txt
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
import e15_run as e15  # noqa: E402
import e16_run as e16  # noqa: E402
import pilot_v2 as v2  # noqa: E402
from e13_pilot_check import CONCEDE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5-14b-instruct-q4_K_M")
ap.add_argument("--e16run", default=None)
ap.add_argument("--h2c", default=str(HERE.parents[1] / "annotation" / "2026-10-23-h2c-40"))
args = ap.parse_args()
RUN16 = Path(args.e16run) if args.e16run else e16.out_dir()
RUN15 = e15.out_dir()
OUT = HERE / "results"
N_BOOT = 2000
rng = np.random.default_rng(0)
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

sel = pd.read_csv(RUN16 / "selected_days.csv")
e16r = {r["uid"]: r for r in jl(RUN16 / "e16.jsonl")}
if {r["e16_hash"] for r in e16r.values()} != {e16.E16_HASH}:
    sys.exit(f"e16.jsonl holds prompt versions {set(r['e16_hash'] for r in e16r.values())}, expected {e16.E16_HASH}")
inp = {r["uid"]: r for r in jl(RUN16 / "e16_days.jsonl")}
if set(e16r) != set(inp):
    sys.exit(f"incomplete: {len(e16r)}/{len(inp)}")
v1 = {r["uid"]: r for r in jl(RUN15 / "v1.jsonl")}
v2r = {r["uid"]: r for r in jl(RUN15 / "v2.jsonl")}

rows = []
for uid, r in e16r.items():
    tk, d, s = uid.split("|")
    if s == "s0":
        q = v1[f"{tk}|{d}|v1"]
        both, plain = pp(q["debate_split_bullfirst"]), pp(q["plain_split_fwd"])
    else:
        q = v2r[f"{tk}|{d}|s2"]
        both, plain = pp(q["debate_split"]), pp(q["plain_split"])
    rows.append({"ticker": tk, "date": d, "seed": s, "both": both, "plain": plain,
                 "bearonly": pp(r["bearonly_split"]), "bullonly": pp(r["bullonly_split"]),
                 "argsonly": pp(r["argsonly_split"]), "bear_concede": bool(CONCEDE.search(inp[uid]["bear"]))})
S = pd.DataFrame(rows).merge(sel[["ticker", "date", "stratum"]], on=["ticker", "date"])
S["day"] = S.ticker + "|" + S.date
VAR = ["both", "bearonly", "bullonly", "argsonly", "plain"]
W = {v: S.pivot(index="day", columns="seed", values=v) for v in VAR}
days = W["both"].index.values


def boot(fn):
    idx = np.arange(len(days))
    vals = [fn(rng.choice(idx, len(idx))) for _ in range(N_BOOT)]
    return np.nanpercentile(vals, [2.5, 97.5])


retest = lambda v, i=slice(None): spearmanr(W[v]["s0"].values[i], W[v]["s2"].values[i], nan_policy="omit")[0]
L = [f"E16 — DEBATE ABLATION (no prices read). E16 hash {e16.E16_HASH}",
     f"{len(days)} days × 2 tweet samples; strata {sel.stratum.value_counts().to_dict()}", ""]
L.append("== ① test–retest Spearman, seed 0 vs seed 2 (95% bootstrap over days); difference from `both` (paired)")
for v in VAR:
    r = retest(v)
    lo, hi = boot(lambda i: retest(v, i))
    line = f"  {v:9s} {r:5.2f} [{lo:5.2f}, {hi:5.2f}]"
    if v != "both":
        dlo, dhi = boot(lambda i: retest(v, i) - retest("both", i))
        line += f"   − both: {r - retest('both'):+.2f} [{dlo:+.2f}, {dhi:+.2f}]"
    L.append(line)
L.append("== ② agreement with `both` on the same sample (Spearman, both samples pooled)")
L.append("  " + "  ".join(f"{v} {spearmanr(S[v], S.both, nan_policy='omit')[0]:.2f}" for v in VAR[1:]))
L.append("== ③ mean SPLIT when the bear concedes no support vs not "
         f"(bear concedes on {S.bear_concede.mean():.1%} of samples)")
for v in VAR:
    a, b = S.loc[S.bear_concede, v].mean(), S.loc[~S.bear_concede, v].mean()
    L.append(f"  {v:9s} concedes {a:.3f}  not {b:.3f}  gap {b - a:+.3f}")
L.append("  parse failures: " + ", ".join(f"{v} {int(S[v].isna().sum())}" for v in VAR))
L.append("")

# ---------------- ⑤ H2c human ratings ----------------
files = sorted(Path(args.h2c).glob("H2C_*.xlsx"))
files = [f for f in files if f.name != "H2C_TEMPLATE.xlsx"]
if not files:
    L.append("== ⑤ H2c: no rating files yet (H2C_<initials>.xlsx in annotation/2026-10-23-h2c-40/)")
else:
    from openpyxl import load_workbook
    key = pd.read_csv(Path(args.h2c) / "key.csv")
    rat = []
    for f in files:
        for row in load_workbook(f, data_only=True)["Rate"].iter_rows(values_only=True):
            if row[1] == "RATE":
                rat.append({"rater": f.stem[4:], "day_no": int(row[0]), "divided": row[3], "lean": row[4], "share": row[5]})
    H = pd.DataFrame(rat).merge(key, on="day_no")
    H["day"] = H.ticker + "|" + H.date
    for c in ("divided", "lean", "share"):
        H[c] = pd.to_numeric(H[c], errors="coerce") / 100
    L.append(f"== ⑤ H2c: {len(files)} raters {sorted(H.rater.unique())}; missing ratings {int(H.divided.isna().sum())}")
    wide = H.pivot(index="day", columns="rater", values="divided")
    pair = [spearmanr(wide[a], wide[b], nan_policy="omit")[0] for i, a in enumerate(wide) for b in list(wide)[i + 1:]]
    if pair:
        X = wide.dropna().values
        n, k = X.shape
        ms_r = k * X.mean(1).var(ddof=1)
        ms_c = n * X.mean(0).var(ddof=1)
        ms_e = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()) ** 2).sum() / ((n - 1) * (k - 1))
        icc1 = (ms_r - ms_e) / (ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n)
        icck = (ms_r - ms_e) / (ms_r + (ms_c - ms_e) / n)
        L.append(f"  rater agreement (Divided): pairwise Spearman {np.round(pair, 2).tolist()}; "
                 f"ICC(2,1) {icc1:.2f}, ICC(2,{k}) {icck:.2f}")
    hum = H.groupby("day")[["divided", "lean", "share"]].mean()
    M = S[S.seed == "s0"].set_index("day").join(hum, how="inner")
    v2s = []
    for d in M.index:
        tk, dt = d.split("|")
        q, a2, a3 = v1[f"{tk}|{dt}|v1"], v2r[f"{tk}|{dt}|s2"], v2r[f"{tk}|{dt}|s3"]
        v2s.append({"day": d,
                    "both_v2": ((pp(q["debate_split_bullfirst"]) + pp(q["debate_split_bearfirst"])) / 2
                                + pp(a2["debate_split"]) + pp(a3["debate_split"])) / 3,
                    "plain_v2": ((pp(q["plain_split_fwd"]) + pp(q["plain_split_rev"])) / 2
                                 + pp(a2["plain_split"]) + pp(a3["plain_split"])) / 3})
    M = M.join(pd.DataFrame(v2s).set_index("day"))
    cols = VAR + ["both_v2", "plain_v2"]
    for scope, m in [("random 20", M[M.stratum == "h2c_random"]), ("all 40", M)]:
        L.append(f"  Spearman with the human mean Divided, {scope}: " +
                 "  ".join(f"{c} {spearmanr(m[c], m.divided, nan_policy='omit')[0]:.2f}" for c in cols))
    dm = M[M.stratum == "h2c_differ"]
    for a, b in [("both_v2", "plain_v2"), ("both", "plain")]:
        err = (dm[a] - dm.divided).abs() - (dm[b] - dm.divided).abs()
        bs = [err.values[rng.integers(0, len(err), len(err))].mean() for _ in range(N_BOOT)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        L.append(f"  differ 20: |{a} − human| − |{b} − human| = {err.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] "
                 f"(negative = {a} closer); {a} closer on {(err < 0).sum()} of {len(err)} days")

txt = "\n".join(L)
print(txt)
(OUT / f"e16_{args.model}.txt").write_text(txt + "\n")
