"""Item 1: the volatility baseline on held-out days (no text yet).

Replaces the in-sample R² ≈ 0.54 quoted at the 10/14 TA meeting with a proper split:
fit on the first 70% of trading days, test on the last 30%, on the text universe
(stock-days with ≥ 10 kept tweets) and, for reference, on all stock-days.

    python vol_baseline.py        → prints a table, writes results/vol_baseline.txt
"""
from pathlib import Path

from panel import build_panel, evaluate

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)

MODELS = {
    "B0  ticker FE + log σ_t": ["lvol"],
    "B1  + log VIX + log(1+tweets)   (10/14 baseline)": ["lvol", "lvix", "ln_n"],
    "B2  + HAR weekly & monthly": ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n"],
}

panel, cut = build_panel()
L = [f"Panel: {len(panel)} stock-days, {panel.day.min():%Y-%m-%d} … {panel.day.max():%Y-%m-%d}; "
     f"train < {cut:%Y-%m-%d} ≤ test",
     f"Text universe (≥ 10 kept tweets): {panel.text_ok.sum()} stock-days "
     f"(train {((panel.split == 'train') & panel.text_ok).sum()}, test {((panel.split == 'test') & panel.text_ok).sum()})",
     "Target: log of next-day Parkinson volatility. R² on the test set uses the test-set mean as reference.", ""]
for universe, label in [("text_ok", "TEXT UNIVERSE (where disagreement is measurable)"), (None, "ALL STOCK-DAYS")]:
    L.append(label)
    L.append(f"  {'model':52s} {'R² train':>8s} {'R² test':>8s} {'MSE test':>9s}")
    for name, cols in MODELS.items():
        m = evaluate(panel, cols, universe)
        L.append(f"  {name:52s} {m['r2_train']:8.3f} {m['r2_test']:8.3f} {m['mse_test']:9.4f}")
    L.append("")

m = evaluate(panel, MODELS["B1  + log VIX + log(1+tweets)   (10/14 baseline)"])
L.append("B1 coefficients (text universe, train), day-clustered SE:")
for k in ["lvol", "lvix", "ln_n"]:
    L.append(f"  {k:6s} {m['beta'][k]:7.3f}  (se {m['se'][k]:.3f})")

text = "\n".join(L)
(OUT / "vol_baseline.txt").write_text(text + "\n")
print(text)
