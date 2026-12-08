"""What does the debate change, compared with asking directly? (pre-spec: topic/2026-11-23-final-additions-prespec.md §B)

The instructor's question at the final presentation: "what signals got cleaned up?" EXPLORATORY and descriptive:
existing E15 outputs only (Top Companies, 6,285 stock-days), no new model calls, no prices.

  B1  debate and no-debate SPLIT by the day's lean (no-debate LEAN), with how often each side concedes
  B2  the same by STANCE quartile (share of the 30 tweets that take a side; by definition, no side → SPLIT 0)
  B3  what each SPLIT tracks: OLS with ticker fixed effects on LEAN, |LEAN|, STANCE and the two concession flags
  B4  where the debate loses stability: seed 0 vs seed 2 (one order each, as in cost_reliability.py), split by whether
      the concession status is the same in both samples, and by STANCE / |LEAN| tercile
  B5  what the H2c raters' "Divided" tracks on the 40 days (STANCE, |LEAN|), next to the two SPLITs

    python explore_1123.py   → results/explore_1123.txt
"""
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
import pilot_v2 as v2  # noqa: E402
from e13_pilot_check import CONCEDE  # noqa: E402

jl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
rho = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
rng = np.random.default_rng(0)
conc = lambda s: bool(CONCEDE.search(s or ""))

v1 = jl(e15.out_dir() / "v1.jsonl")
st = {r["uid"]: pp(r["stance"]) for r in jl(e15.out_dir() / "stance.jsonl")}
v2r = {r["uid"]: r for r in jl(e15.out_dir() / "v2.jsonl")}
rows = []
for r in v1:
    tk, d, _ = r["uid"].split("|")
    row = {"day": f"{tk}|{d}", "ticker": tk,
           "S_deb": (pp(r["debate_split_bullfirst"]) + pp(r["debate_split_bearfirst"])) / 2,
           "S_dir": (pp(r["plain_split_fwd"]) + pp(r["plain_split_rev"])) / 2,
           "L_deb": (pp(r["debate_lean_bullfirst"]) + pp(r["debate_lean_bearfirst"])) - 1,     # 2·mean − 1
           "L_dir": (pp(r["plain_lean_fwd"]) + pp(r["plain_lean_rev"])) - 1,
           "STANCE": st.get(r["uid"], np.nan), "bull_conc": conc(r["bull"]), "bear_conc": conc(r["bear"]),
           # one-order readings for the retest (as cost_reliability.py)
           "S_deb0": pp(r["debate_split_bullfirst"]), "S_dir0": pp(r["plain_split_fwd"])}
    q = v2r.get(f"{tk}|{d}|s2")
    if q:
        row.update(S_deb2=pp(q["debate_split"]), S_dir2=pp(q["plain_split"]), STANCE2=pp(q["stance"]),
                   conc2=conc(q["bull"]) or conc(q["bear"]))
    rows.append(row)
D = pd.DataFrame(rows)
D["gap"] = D.S_deb - D.S_dir
D["absL"] = D.L_dir.abs()
D["any_conc"] = D.bull_conc | D.bear_conc
L = ["What the debate changes vs asking directly — EXPLORATORY, descriptive (E15 Top Companies outputs, no prices)",
     f"{len(D):,} stock-days; SPLIT and LEAN = mean of the two orders (E15 v1, seed 0); LEAN on −1…+1", ""]


def table(by, labels):
    g = D.groupby(by, observed=True)
    T = pd.DataFrame({"days": g.size(), "SPLIT debate": g.S_deb.mean(), "SPLIT direct": g.S_dir.mean(),
                      "debate − direct": g.gap.mean(), "bull side concedes": g.bull_conc.mean(),
                      "bear side concedes": g.bear_conc.mean()})
    T.index = labels
    return T.to_string(float_format=lambda x: f"{x:.2f}")


# B1
bins = pd.cut(D.L_dir, [-1.01, -0.5, -0.2, 0.2, 0.5, 1.01])
L += ["== B1. by the day's lean (no-debate LEAN)", table(bins, ["strong bear (< −0.5)", "bear (−0.5…−0.2)",
      "neutral (|L| ≤ 0.2)", "bull (0.2…0.5)", "strong bull (> 0.5)"]), ""]

# B2
D["st_q"] = pd.cut(D.STANCE, [-0.01, 0.15, 0.30, 0.45, 1.01], labels=False)
lab = ["STANCE ≤ 0.15", "0.15 < STANCE ≤ 0.30", "0.30 < STANCE ≤ 0.45", "STANCE > 0.45"]
L += ["== B2. by STANCE (share of the 30 tweets that take a side; definition: nobody takes a side → SPLIT 0)",
      table("st_q", lab), ""]

# B3
L.append("== B3. what each SPLIT tracks: OLS, ticker fixed effects, standardized predictors (coef = change per 1 SD)")
X = D[["L_dir", "absL", "STANCE"]].apply(lambda c: (c - c.mean()) / c.std())
X["bull concedes"], X["bear concedes"] = D.bull_conc.astype(float), D.bear_conc.astype(float)
fe = pd.get_dummies(D.ticker).astype(float)
ok = X.notna().all(1)
for y, name in [("S_deb", "SPLIT debate"), ("S_dir", "SPLIT direct"), ("gap", "debate − direct")]:
    m = ok & D[y].notna()
    A = np.column_stack([fe[m].values, X[m].values])
    b, *_ = np.linalg.lstsq(A, D.loc[m, y].values, rcond=None)
    res = D.loc[m, y].values - A @ b
    b0, *_ = np.linalg.lstsq(fe[m].values, D.loc[m, y].values, rcond=None)
    r2 = 1 - res.var() / (D.loc[m, y].values - fe[m].values @ b0).var()
    L.append(f"   {name:16s} R² beyond ticker {r2:.2f}: " +
             ", ".join(f"{c} {v:+.3f}" for c, v in zip(X.columns, b[fe.shape[1]:])))
L.append("   (LEAN, |LEAN|, STANCE per 1 SD; concession flags = difference when that side concedes)")
L.append("")

# B4
L.append("== B4. where the debate loses stability: seed 0 vs seed 2, one order each (Spearman across days)")
R = D.dropna(subset=["S_deb2"]).copy()
R["same_conc"] = R.any_conc == R.conc2
R["st_t"] = pd.qcut(((R.STANCE + R.STANCE2) / 2).rank(method="first"), 3, labels=["low", "mid", "high"])
R["absL_t"] = pd.qcut(R.absL.rank(method="first"), 3, labels=["low", "mid", "high"])


def ci(a, b, n=1000):
    a, b = np.asarray(a), np.asarray(b)
    v = [rho(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return np.nanpercentile(v, [2.5, 97.5])


def line(lab, sub):
    cd, cp = ci(sub.S_deb0, sub.S_deb2), ci(sub.S_dir0, sub.S_dir2)
    return (f"   {lab:44s} n {len(sub):5,d}  debate {rho(sub.S_deb0, sub.S_deb2):.2f} [{cd[0]:.2f}, {cd[1]:.2f}]  "
            f"direct {rho(sub.S_dir0, sub.S_dir2):.2f} [{cp[0]:.2f}, {cp[1]:.2f}]  "
            f"mean |Δ| debate {(sub.S_deb0 - sub.S_deb2).abs().mean():.3f} direct {(sub.S_dir0 - sub.S_dir2).abs().mean():.3f}")


L.append(line("all days", R))
L.append(f"   concession status differs between the two samples on {(~R.same_conc).mean():.0%} of days")
L.append(line("same concession status in both samples", R[R.same_conc]))
L.append(line("concession status flips between samples", R[~R.same_conc]))
for t in ["low", "mid", "high"]:
    L.append(line(f"STANCE tercile {t}", R[R.st_t == t]))
for t in ["low", "mid", "high"]:
    L.append(line(f"|LEAN| tercile {t}", R[R.absL_t == t]))
L.append("")

# B5
L.append("== B5. the 40 H2c days: what the raters' 'Divided' (3-rater mean) tracks (Spearman; descriptive, ICC 0.35)")
H2 = ANN / "2026-10-23-h2c-40"
hkey = pd.read_csv(H2 / "key.csv")
from openpyxl import load_workbook  # noqa: E402
rat = []
for f in sorted(H2.glob("H2C_*.xlsx")):
    if f.name == "H2C_TEMPLATE.xlsx":
        continue
    for row in load_workbook(f, data_only=True)["Rate"].iter_rows(values_only=True):
        if row[1] == "RATE":
            rat.append({"day_no": int(row[0]), "divided": row[3], "share": row[5] if len(row) > 5 else None})
Rt = pd.DataFrame(rat)
Rt["divided"] = pd.to_numeric(Rt.divided, errors="coerce") / 100
hkey["day"] = hkey.ticker + "|" + hkey.date
Hm = hkey.set_index("day_no").join(Rt.groupby("day_no").divided.mean()).set_index("day")
Hm = Hm.join(D.set_index("day")[["S_deb0", "S_dir0", "STANCE", "absL", "L_dir", "any_conc"]])
L.append("   (SPLIT = one order, bull first / oldest first, the reading rq1.txt's pre-registered H2c comparison used)")
for c, nm in [("STANCE", "STANCE (model)"), ("absL", "|LEAN| (no debate)"), ("L_dir", "LEAN (no debate)"),
              ("S_deb0", "SPLIT debate"), ("S_dir0", "SPLIT direct")]:
    L.append(f"   human Divided vs {nm:20s} ρ {rho(Hm.divided, Hm[c]):+.2f}")
L.append(f"   human Divided when a debate side concedes {Hm.divided[Hm.any_conc == True].mean():.2f} "  # noqa: E712
         f"(n {(Hm.any_conc == True).sum()}) vs not {Hm.divided[Hm.any_conc == False].mean():.2f} "  # noqa: E712
         f"(n {(Hm.any_conc == False).sum()})")  # noqa: E712

(OUT / "explore_1123.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
