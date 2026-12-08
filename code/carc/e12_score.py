"""E12 (RQ1), step 2: score the filled labelling sheets.

Reads every ../../annotation/2026-10-21-e12-100/E12_<initials>.xlsx (TEMPLATE skipped) and key.csv. Reports:

  1. Inter-annotator agreement: Fleiss' kappa over bullish / bearish / no view — the ceiling for any model.
  2. Stance filter: does the model's has_view match the human majority ("view" = bullish or bearish)?
  3. Direction, the core RQ1 question: on tweets the human majority calls bullish or bearish, how often does
     each arm (single call, debate) get the side right? Reported per stratum, and re-weighted to the whole run
     with the stratum population sizes (the "differ" stratum is oversampled on purpose).
  4. Human disagreement vs model d (Spearman), on tweets where ≥ 2 annotators gave a side.

    python e12_score.py            (or: python e12_score.py <folder with key.csv and the sheets>)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ANN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "annotation" / "2026-10-21-e12-100"
key = pd.read_csv(ANN / "key.csv").set_index("item")

labels = {}
for f in sorted(ANN.glob("E12_*.xlsx")):
    if "TEMPLATE" in f.name:
        continue
    df = pd.read_excel(f, sheet_name="Label")
    labels[f.stem.split("_", 1)[1]] = df.set_index("Item")["Label"].astype(str).str.strip().str.lower().replace("nan", np.nan)
if len(labels) < 2:
    sys.exit(f"need at least 2 filled sheets in {ANN}, found {len(labels)}")
lab = pd.DataFrame(labels)
cats = ["bullish", "bearish", "no view"]
counts = pd.DataFrame({c: (lab == c).sum(1) for c in cats})
k = lab.notna().sum(1)


def fleiss(counts, k):
    ok = k >= 2
    c, n = counts[ok].values, k[ok].values.astype(float)
    P_i = ((c ** 2).sum(1) - n) / (n * (n - 1))
    p_j = c.sum(0) / n.sum()
    return (P_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())


d = key.join(counts).join(k.rename("k"))
d["majority"] = counts.idxmax(axis=1).where(counts.max(axis=1) > counts.apply(lambda r: r.nlargest(2).iloc[-1], axis=1))
d["human_view"] = (d.bullish + d.bearish) / d.k
side_n = d.bullish + d.bearish
d["human_d"] = np.where(side_n >= 2, 1 - (2 * d.bullish / side_n.replace(0, np.nan) - 1).abs(), np.nan)
d["d_single"] = 1 - (2 * d.c_single - 1).abs()
d["d_debate"] = 1 - (2 * d.c_debate - 1).abs()
d.to_csv(ANN / "scored_items.csv")

L = [f"{len(labels)} annotators ({', '.join(labels)}), {len(lab)} tweets; ties in the majority are left out",
     f"Fleiss' kappa (bullish / bearish / no view): {fleiss(counts, k):.2f}",
     "label shares: " + ", ".join(f"{c} {(lab == c).values.mean():.0%}" for c in cats), ""]

m = d.dropna(subset=["majority"])
human_has_view = m.majority.isin(["bullish", "bearish"])
L.append(f"Stance filter (n = {len(m)}): model and human majority agree on view / no view for {(m.has_view == human_has_view).mean():.0%}")
L.append(f"  model says view, humans say no view: {((m.has_view) & ~human_has_view).sum()} · "
         f"model says no view, humans say view: {((~m.has_view) & human_has_view).sum()}")
L.append("")

dirn = m[m.majority.isin(["bullish", "bearish"]) & m.has_view]
L.append(f"Direction on stance tweets with a human bullish/bearish majority (n = {len(dirn)}):")
L.append(f"  {'stratum':9s} {'n':>3s} {'single right':>13s} {'debate right':>13s}   (debate 'tie' counts as wrong)")
w_tot = {"single": 0.0, "debate": 0.0}
w_sum = 0.0
for st, g in dirn.groupby("stratum"):
    s_ok = (g.single_side == g.majority).mean()
    d_ok = (g.debate_side == g.majority).mean()
    L.append(f"  {st:9s} {len(g):3d} {s_ok:13.0%} {d_ok:13.0%}")
    pop = g.population.iloc[0]
    w_tot["single"] += pop * s_ok
    w_tot["debate"] += pop * d_ok
    w_sum += pop
if w_sum:
    L.append(f"  re-weighted to all stance tweets: single {w_tot['single'] / w_sum:.1%}, debate {w_tot['debate'] / w_sum:.1%}")
L.append("")

h = d.dropna(subset=["human_d"])
L.append(f"Human disagreement vs model d (tweets with ≥ 2 sides given, n = {len(h)}):")
for col in ["d_single", "d_debate"]:
    x = h.dropna(subset=[col])
    rho, p = spearmanr(x[col], x.human_d) if len(x) > 2 else (np.nan, np.nan)
    L.append(f"  Spearman({col}, human_d) = {rho:.2f}  (p {p:.3f}, n {len(x)})")
text = "\n".join(L)
(ANN / "summary.txt").write_text(text + "\n")
print(text)
