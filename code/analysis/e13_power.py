"""E13 power analysis — run BEFORE any E13 measure exists (pre-specification: project/topic/2026-10-20-e13-prespec.md).

How much signal could the E13 primary regression detect, given our panel?
Simulation on the real panel: keep the real controls and the real residual structure, inject a disagreement effect of
known size, and count how often the day-clustered test rejects.

  y_sim = ŷ(controls) + e · w_day + β · z
    ŷ, e     fitted values and residuals of next-day log volatility on the E13 controls (real data)
    w_day    one Rademacher sign per trading day (wild cluster bootstrap: keeps heteroskedasticity and the
             within-day correlation across tickers, removes any real link between e and z)
    z        stand-in for the disagreement measure, residualised on the controls; β set so that adding z raises
             in-sample R² by ΔR²

Stand-ins for z (no E13 measure exists yet, so these only give its distribution a realistic shape):
  gauss      i.i.d. normal                                            (the textbook case)
  SD_e11     E11 std of c across stance tweets, debate arm            (real, skewed, 64 days filled)
  AF_e11     E11 Antweiler–Frank, debate arm                          (real, 0 on most days: the E11 problem)
Panels: 856 stock-days with >= 10 kept tweets (E11), and 1,249 with >= 5 (only the gaussian stand-in exists there).

H1  test of z alone (α = 0.05; α = 0.05/5 = 0.01 for the worst Holm step among the five secondary arms).
H2a debate vs no-debate: z1, z2 correlated ρ, y depends on z1 only; test z1 with both in the regression.
Human check (H2c): the smallest Spearman correlation n rated stock-days detect with 80% power (Fisher z).

    python e13_power.py      → results/e13_power.txt
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from panel import DATA, TICKERS, build_panel, design, earnings_flags

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
N_SIM = 2000
GRID = [0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02]
rng = np.random.default_rng(0)


def prep(min_tweets):
    P, _ = build_panel()
    P = earnings_flags(P[P.n_keep >= min_tweets])
    sd = pd.read_csv(OUT / "e11_qwen2.5-14b-instruct-q4_K_M_stockday.csv", parse_dates=["trading_day"])
    P = P.merge(sd.rename(columns={"trading_day": "day"})[["ticker", "day", "n_view", "view_share", "B_debate",
                                                           "SD_debate", "AF_debate"]], on=["ticker", "day"], how="left")
    P["ln_nview"] = np.log1p(P.n_view.fillna(0))
    P["view_share"] = P.view_share.fillna(0)
    P["no_view"] = (P.n_view.fillna(0) == 0).astype(float)
    P["lean"] = P.B_debate.fillna(P.B_debate.mean())          # stand-in for the sentiment-level control
    return P.reset_index(drop=True)


CTRL_856 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "view_share", "ln_nview", "no_view",
            "earn_today", "earn_next", "lean"]
CTRL_1249 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n", "earn_today", "earn_next"]   # no E11 scores below 10 tweets


class Sim:
    """Fixed design X (controls + test columns); fast clustered-t for many simulated y."""

    def __init__(self, P, ctrl, zs):
        self.C = design(P, ctrl)
        self.X = np.column_stack([self.C] + zs)
        self.k = len(zs)
        self.A = np.linalg.pinv(self.X.T @ self.X)
        _, self.dix = np.unique(P.day.values, return_inverse=True)
        self.nd = self.dix.max() + 1

    def t_last(self, Y):
        """Y: n × S. Day-clustered t-value of the first test column (index −k), one per column of Y."""
        B = self.A @ self.X.T @ Y
        R = Y - self.X @ B
        j = self.X.shape[1] - self.k
        out = np.empty(Y.shape[1])
        for s in range(Y.shape[1]):
            S = np.zeros((self.nd, self.X.shape[1]))
            np.add.at(S, self.dix, self.X * R[:, s:s + 1])
            V = self.A @ (S.T @ S) @ self.A
            out[s] = B[j, s] / np.sqrt(V[j, j])
        return out


def resid_on(C, v):
    b, *_ = np.linalg.lstsq(C, v, rcond=None)
    return v - C @ b


def base_fit(P, ctrl):
    C = design(P, ctrl)
    b, *_ = np.linalg.lstsq(C, P.y.values, rcond=None)
    return C, C @ b, P.y.values - C @ b


def power_h1(P, ctrl, z_raw, label):
    C, yhat, e = base_fit(P, ctrl)
    z = resid_on(C, (z_raw - z_raw.mean()) / z_raw.std())
    sim = Sim(P, ctrl, [z])
    _, dix = np.unique(P.day.values, return_inverse=True)
    vy = P.y.var()
    rows = []
    for d in GRID:
        beta = np.sqrt(d * vy / z.var())
        W = rng.choice([-1.0, 1.0], size=(dix.max() + 1, N_SIM))[dix]
        Y = yhat[:, None] + e[:, None] * W + beta * z[:, None]
        t = sim.t_last(Y)
        rows.append((d, np.mean(np.abs(t) > norm.ppf(0.975)), np.mean(np.abs(t) > norm.ppf(1 - 0.01 / 2))))
    # size check: no effect
    W = rng.choice([-1.0, 1.0], size=(dix.max() + 1, N_SIM))[dix]
    t0 = sim.t_last(yhat[:, None] + e[:, None] * W)
    return label, len(P), np.mean(np.abs(t0) > norm.ppf(0.975)), rows


def power_h2(P, ctrl, z1_raw, rho):
    """z2 = ρ z1 + √(1−ρ²) u; y depends on z1 only, with total ΔR² d (z1 alone). Test z1 given z2."""
    C, yhat, e = base_fit(P, ctrl)
    z1 = resid_on(C, (z1_raw - z1_raw.mean()) / z1_raw.std())
    z1 = z1 / z1.std()
    u = resid_on(C, rng.standard_normal(len(P)))
    u = resid_on(z1[:, None], u / u.std())
    u = u / u.std()
    z2 = rho * z1 + np.sqrt(1 - rho ** 2) * u
    sim = Sim(P, ctrl + [], [z1, z2])
    _, dix = np.unique(P.day.values, return_inverse=True)
    vy = P.y.var()
    out = []
    for d in [0.003, 0.005, 0.01, 0.02]:
        beta = np.sqrt(d * vy)
        W = rng.choice([-1.0, 1.0], size=(dix.max() + 1, N_SIM))[dix]
        t = sim.t_last(yhat[:, None] + e[:, None] * W + beta * z1[:, None])
        out.append((d, np.mean(np.abs(t) > norm.ppf(0.975))))
    return out


L = ["E13 POWER ANALYSIS (simulation on the real panel; no E13 measure exists yet)",
     f"{N_SIM} simulations per cell; power = share of simulations where |t| (day-clustered) exceeds the cut-off", ""]

P856, P1249 = prep(10), prep(5)
C, yhat, e = base_fit(P856, CTRL_856)
L.append(f"E13 controls, 856 stock-days: in-sample R² {1 - e.var() / P856.y.var():.4f} "
         f"(E11 controls gave 0.5571); earnings-reaction rows: today {int(P856.earn_today.sum())}, "
         f"next day {int(P856.earn_next.sum())}")
C2, _, e2 = base_fit(P1249, CTRL_1249)
L.append(f"E13 controls, 1,249 stock-days (>= 5 tweets): in-sample R² {1 - e2.var() / P1249.y.var():.4f}; "
         f"earnings next day {int(P1249.earn_next.sum())}")
L.append("For reference, E11's primary arms added ΔR² 0.0019 (debate), 0.0027 (single), 0.0032 (persona).")
L.append("")

jobs = [(P856, CTRL_856, rng.standard_normal(len(P856)), "gauss, n 856"),
        (P856, CTRL_856, P856.SD_debate.fillna(P856.SD_debate.mean()).values, "SD_e11, n 856"),
        (P856, CTRL_856, P856.AF_debate.fillna(P856.AF_debate.mean()).values, "AF_e11, n 856"),
        (P1249, CTRL_1249, rng.standard_normal(len(P1249)), "gauss, n 1249")]
L.append("== H1: power to detect the primary measure (two-sided)")
L.append(f"  {'stand-in':<16} {'size':>5}   " + "  ".join(f"{d:>6.4f}" for d in GRID) + "   ← ΔR²")
for P, ctrl, z, lab in jobs:
    lab, n, size, rows = power_h1(P, ctrl, z, lab)
    L.append(f"  {lab:<16} {size:5.3f}   " + "  ".join(f"{r[1]:6.2f}" for r in rows) + "   α 0.05")
    L.append(f"  {'':<16} {'':>5}   " + "  ".join(f"{r[2]:6.2f}" for r in rows) + "   α 0.01")
L.append("  size = rejection rate with no effect at α 0.05 (should be about 0.05)")
L.append("")

# analytic minimum detectable ΔR² (ordinary OLS, no clustering) for comparison
L.append("== Analytic minimum detectable ΔR² at 80% power, ordinary OLS (f² = ΔR² / (1 − R²))")
for n, r2 in [(856, 1 - e.var() / P856.y.var()), (1249, 1 - e2.var() / P1249.y.var())]:
    for a in [0.05, 0.01]:
        lam = (norm.ppf(1 - a / 2) + norm.ppf(0.8)) ** 2
        L.append(f"  n {n:>5}  α {a:<4}  ΔR² {lam / n * (1 - r2):.4f}")
L.append("")

L.append("== H2a: power for 'debate adds to no-debate' (both in the regression; y depends on debate only)")
L.append("  rows: correlation ρ between the two measures; columns: ΔR² of debate alone")
L.append(f"  {'':<14}" + "  ".join(f"{d:>6.3f}" for d in [0.003, 0.005, 0.01, 0.02]))
for P, ctrl, lab in [(P856, CTRL_856, "n 856"), (P1249, CTRL_1249, "n 1249")]:
    for rho in [0.5, 0.7, 0.9]:
        rows = power_h2(P, ctrl, rng.standard_normal(len(P)), rho)
        L.append(f"  {lab}, ρ {rho:<4}" + "  ".join(f"{r[1]:6.2f}" for r in rows))
sd = pd.read_csv(OUT / "e11_qwen2.5-14b-instruct-q4_K_M_stockday.csv")
L.append(f"  reference, E11 tweet-level measures across stock-days: corr(SD debate, SD single) "
         f"{sd.SD_debate.corr(sd.SD_single):.2f}, corr(AF debate, AF single) {sd.AF_debate.corr(sd.AF_single):.2f}")
L.append("")

L.append("== H2c: human ratings of stock-days — smallest Spearman ρ detectable with 80% power (α 0.05, Fisher z)")
for n in [30, 40, 60]:
    L.append(f"  n {n}: ρ >= {np.tanh((norm.ppf(0.975) + norm.ppf(0.8)) / np.sqrt(n - 3)):.2f}")

txt = "\n".join(L)
print(txt)
(OUT / "e13_power.txt").write_text(txt + "\n")
