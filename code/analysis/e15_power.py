"""E15 power analysis — before any E15 measure exists (pre-specification: project/topic/2026-10-21-e15-prespec.md).

Same simulation as e13_power.py, on the E15 panel (5 tickers, 2015–2019), with one addition: measurement error.
  y_sim = ŷ(controls) + e · w_day + β · s          s = the true disagreement (standard normal, residualised)
  z     = √r · s + √(1 − r) · u                    what the LLM measure sees, with test–retest reliability r
β is set so that the TRUE signal s adds ΔR² to next-day log volatility; the test is on z.
  r = 1.00   no measurement error (what the E13 power analysis assumed)
  r = 0.83   v2 (E14: three tweet samples)
  r = 0.58   v1 (one tweet sample; E13 / E14)
Controls: E13's (ticker FE, log σ_t, 5- & 22-day mean, log VIX, log(1 + tweets), earnings today / next day). The
pre-specified LEAN and |LEAN| controls cannot be included yet (no E15 measure exists); in E13 they absorbed much of
SPLIT's variation, so this is an upper bound on power.

    python e15_power.py      → results/e15_power.txt
"""
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import norm

from panel import build_panel, design, earnings_flags

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "processed_e15"
TICKERS = ["AAPL", "AMZN", "GOOGL", "MSFT", "TSLA"]
OUT = HERE / "results"
N_SIM = 2000
GRID = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01]
CTRL = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]
rng = np.random.default_rng(0)

P, cut = build_panel(DATA, TICKERS)
P = earnings_flags(P[P.n_keep >= 5], DATA).reset_index(drop=True)
C = design(P, CTRL, TICKERS)
b, *_ = np.linalg.lstsq(C, P.y.values, rcond=None)
yhat, e = C @ b, P.y.values - C @ b
_, dix = np.unique(P.day.values, return_inverse=True)
G = dix.max() + 1
D = csr_matrix((np.ones(len(P)), (dix, np.arange(len(P)))), shape=(G, len(P)))
vy = P.y.var()


def resid(v):
    bb, *_ = np.linalg.lstsq(C, v, rcond=None)
    r = v - C @ bb
    return r / r.std()


def clustered_t(X, Y, j):
    """Day-clustered t of column j for every column of Y at once: V_jj = Σ_days (Σ_i∈day a_j·x_i · resid_i)²."""
    A = np.linalg.pinv(X.T @ X)
    B = A @ X.T @ Y
    R = Y - X @ B
    xa = X @ A[j]
    q = D @ (xa[:, None] * R)                    # days × simulations
    return B[j] / np.sqrt((q ** 2).sum(axis=0) * G / (G - 1))


def power(delta, r, alpha=0.05, rho_other=None):
    s = resid(rng.standard_normal(len(P)))
    z = resid(np.sqrt(r) * s + np.sqrt(1 - r) * rng.standard_normal(len(P)))
    cols = [z]
    if rho_other is not None:            # H2a: a second measure correlated rho with z; test z given it
        u = resid(rng.standard_normal(len(P)))
        u = u - (u @ z) / (z @ z) * z
        cols.append(rho_other * z + np.sqrt(1 - rho_other ** 2) * u / u.std())
    X = np.column_stack([C] + cols)
    W = rng.choice([-1.0, 1.0], size=(G, N_SIM))[dix]
    Y = yhat[:, None] + e[:, None] * W + np.sqrt(delta * vy) * s[:, None]
    t = clustered_t(X, Y, C.shape[1])
    return np.mean(np.abs(t) > norm.ppf(1 - alpha / 2))


L = ["E15 POWER ANALYSIS (simulation on the real E15 panel; no E15 measure exists yet)",
     f"stock-days {len(P)} on {G} trading days, tickers {TICKERS}; controls-only in-sample R² {1 - e.var() / vy:.4f}; "
     f"earnings reaction rows today {int(P.earn_today.sum())}, next day {int(P.earn_next.sum())}",
     f"{N_SIM} simulations per cell; ΔR² = what the TRUE disagreement adds; the test uses the noisy measure", ""]
W0 = rng.choice([-1.0, 1.0], size=(G, N_SIM))[dix]
t0 = clustered_t(np.column_stack([C, resid(rng.standard_normal(len(P)))]), yhat[:, None] + e[:, None] * W0, C.shape[1])
L.append(f"size check (no effect, α 0.05): {np.mean(np.abs(t0) > 1.96):.3f}")
L.append("")
L.append("== H1: power (two-sided)")
L.append(f"  {'reliability':<22}" + "  ".join(f"{d:>7.4f}" for d in GRID) + "   ← ΔR² of the true signal")
for r, lab in [(1.0, "r 1.00 (no error)"), (0.83, "r 0.83 (v2)"), (0.58, "r 0.58 (v1)")]:
    for alpha in (0.05, 0.025):
        L.append(f"  {lab + f', α {alpha}':<22}" + "  ".join(f"{power(d, r, alpha):7.2f}" for d in GRID))
L.append("  α 0.025 = the stricter Holm step when v1 and v2 are tested together")
L.append("")
L.append("== Analytic minimum detectable ΔR² of the TRUE signal at 80% power (OLS; observed ΔR² ≈ r × true)")
r2 = 1 - e.var() / vy
for r in (1.0, 0.83, 0.58):
    for alpha in (0.05, 0.025):
        lam = (norm.ppf(1 - alpha / 2) + norm.ppf(0.8)) ** 2
        L.append(f"  r {r:.2f}  α {alpha:<5}  ΔR² {lam / len(P) * (1 - r2) / r:.4f}")
L.append("")
L.append("== H2a: debate beyond no-debate (both in the regression; y depends on the debate measure only)")
L.append("  ρ = 0.68 between the two measures (E13 observed); r = reliability of the debate measure")
for r in (0.83, 0.58):
    L.append(f"  r {r:.2f}: " + "  ".join(f"ΔR² {d}: {power(d, r, 0.05, 0.68):.2f}" for d in [0.001, 0.002, 0.003, 0.005]))
txt = "\n".join(L)
print(txt)
(OUT / "e15_power.txt").write_text(txt + "\n")
