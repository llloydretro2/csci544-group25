"""Validity test C, step 2: does the model's disagreement track human disagreement?

Reads every filled copy in ../../annotation/2026-10-19-mini60/ named mini60_<initials>.xlsx
(the TEMPLATE is skipped). Per tweet, with k annotators:

  human_view   share of annotators who gave a stance (bullish or bearish)
  human_d      1 − |2p − 1|, p = share bullish among those who gave a stance (NaN if fewer than 2 did)
               — the same formula as the model's d, so 1 = annotators split evenly, 0 = all agree

and compares them with the model's has_view, d_debate, d_single and d_persona (Spearman), plus
inter-annotator agreement (Fleiss' kappa) as the ceiling for any model.

    python validity_c_score.py              (or: python validity_c_score.py <folder with key.csv and the sheets>)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ANN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "annotation" / "2026-10-19-mini60"
model = pd.read_csv(HERE / "results" / "2026-10-18-v2-mlx-7b-4bit" / "results.csv")
key = pd.read_csv(ANN / "key.csv")

labels = {}
for f in sorted(ANN.glob("mini60_*.xlsx")):
    if "TEMPLATE" in f.name:
        continue
    df = pd.read_excel(f, sheet_name="Label")
    labels[f.stem.split("_", 1)[1]] = df.set_index("Item")["Label"].str.strip().str.lower()
if len(labels) < 2:
    raise SystemExit(f"need at least 2 filled sheets in {ANN}, found {len(labels)}")
lab = pd.DataFrame(labels)                       # items × annotators
cats = ["bullish", "bearish", "no view"]
counts = pd.DataFrame({c: (lab == c).sum(1) for c in cats})
k = lab.notna().sum(1)


def fleiss(counts, k):
    n = k.values.astype(float)
    P_i = ((counts.values ** 2).sum(1) - n) / (n * (n - 1))
    p_j = counts.values.sum(0) / n.sum()
    return (P_i.mean() - (p_j ** 2).sum()) / (1 - (p_j ** 2).sum())


stance = counts.bullish + counts.bearish
items = pd.DataFrame({"human_view": stance / k,
                      "human_d": np.where(stance >= 2, 1 - (2 * counts.bullish / stance.replace(0, np.nan) - 1).abs(), np.nan)})
items = items.join(key.set_index("item")).merge(model, on="row_id")
items.to_csv(ANN / "scored_items.csv", index=False)

L = [f"{len(labels)} annotators ({', '.join(labels)}), {len(lab)} tweets",
     f"Fleiss' kappa (3 labels): {fleiss(counts, k):.2f}",
     f"label shares: " + ", ".join(f"{c} {(lab == c).values.mean():.0%}" for c in cats), "",
     "Does the model's stance call match the humans'?",
     f"  Spearman(has_view, human_view)  {spearmanr(items.has_view, items.human_view)[0]:.2f}",
     f"  model says view: {items.has_view.mean():.0%}   humans' majority says view: {(items.human_view > .5).mean():.0%}", "",
     "Does the model's disagreement track human disagreement? (tweets where ≥ 2 annotators gave a stance)"]
d = items.dropna(subset=["human_d"])
for m in ["d_debate", "d_single", "d_persona", "persona_spread"]:
    rho, p = spearmanr(d[m], d.human_d)
    L.append(f"  Spearman({m:15s}, human_d)  {rho:5.2f}  (p {p:.3f}, n {len(d)})")
L += ["", "The debate earns its keep if its ρ with human_d is clearly above d_single's and d_persona's."]
text = "\n".join(L)
(ANN / "summary.txt").write_text(text + "\n")
print(text)
