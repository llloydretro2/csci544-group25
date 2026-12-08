"""Stock-day panel and the volatility regression shared by every Direction 2 analysis.

One row per (ticker s, trading day t) in the tweet window, for the six usable tickers:

  y          log σ_{s,t+1}        next trading day's Parkinson volatility (from High / Low)
  lvol       log σ_{s,t}          today's volatility
  lvol_w     mean log σ over the last 5 trading days (t−4 … t)     HAR weekly term
  lvol_m     mean log σ over the last 22 trading days               HAR monthly term
  lvix       log VIX close on day t
  ln_n       log(1 + kept tweets assigned to day t)                 tweets posted before day t's close

Tweets are assigned to the first close after they were posted (see ../clean_equinxx.py), so
everything on the right-hand side is known at day t's close; y is the next day.

Evaluation: fit on the first 70% of trading days in the window, test on the last 30%.
The text universe is stock-days with at least 10 kept tweets (where a daily disagreement
score is measurable); that is where models are compared.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "processed"
TICKERS = ["AAPL", "AMD", "AMZN", "META", "NIO", "TSLA"]
TRAIN_FRAC = 0.70
MIN_TWEETS = 10


def build_panel(data=DATA, tickers=TICKERS):
    """data / tickers default to the equinxx set; E15 passes its own (data/processed_e15, five tickers)."""
    p = pd.read_csv(data / "prices.csv", parse_dates=["Date"])
    vix = p[p.ticker == "^VIX"].set_index("Date").Close.rename("vix")
    p = p[p.ticker.isin(tickers)].sort_values(["ticker", "Date"]).copy()
    p["lvol"] = np.log(p.vol_parkinson.clip(lower=1e-6))
    g = p.groupby("ticker").lvol
    p["y"] = g.shift(-1)
    p["lvol_w"] = g.transform(lambda s: s.rolling(5).mean())
    p["lvol_m"] = g.transform(lambda s: s.rolling(22).mean())
    p = p.join(np.log(vix).rename("lvix"), on="Date")

    sd = pd.read_csv(data / "stock_day.csv", parse_dates=["trading_day"])
    p = p.merge(sd[["ticker", "trading_day", "n_keep"]], left_on=["ticker", "Date"],
                right_on=["ticker", "trading_day"], how="left").drop(columns="trading_day")
    lo, hi = sd.trading_day.min(), sd.trading_day.max()
    p = p[(p.Date >= lo) & (p.Date <= hi)].copy()
    p["n_keep"] = p.n_keep.fillna(0).astype(int)
    p["ln_n"] = np.log1p(p.n_keep)
    p = p.dropna(subset=["y", "lvol", "lvol_w", "lvol_m", "lvix"]).rename(columns={"Date": "day"})

    days = np.sort(p.day.unique())
    cut = days[int(len(days) * TRAIN_FRAC)]
    p["split"] = np.where(p.day < cut, "train", "test")
    p["text_ok"] = p.n_keep >= MIN_TWEETS
    return p.reset_index(drop=True), pd.Timestamp(cut)


def design(df, cols, tickers=TICKERS):
    """Ticker fixed effects (one dummy per ticker, no intercept) plus the given columns."""
    fe = pd.get_dummies(df.ticker).reindex(columns=tickers, fill_value=0).astype(float)
    return np.column_stack([fe.values] + [df[c].values for c in cols]) if cols else fe.values


def fit(train, cols):
    X, y = design(train, cols), train.y.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    # standard errors clustered by day (several tickers share a day's market shock)
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for _, idx in train.groupby("day").indices.items():
        u = X[idx].T @ resid[idx]
        meat += np.outer(u, u)
    se = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))
    return beta, se


def predict(df, cols, beta):
    return design(df, cols) @ beta


def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def evaluate(panel, cols, universe="text_ok"):
    """Fit on train rows of the universe, score on its test rows. Returns a dict of metrics."""
    d = panel[panel[universe]] if universe else panel
    tr, te = d[d.split == "train"], d[d.split == "test"]
    beta, se = fit(tr, cols)
    yhat = predict(te, cols, beta)
    return {"cols": cols, "n_train": len(tr), "n_test": len(te),
            "r2_train": r2(tr.y.values, predict(tr, cols, beta)),
            "r2_test": r2(te.y.values, yhat), "mse_test": float(np.mean((te.y.values - yhat) ** 2)),
            "beta": dict(zip(TICKERS + cols, beta)), "se": dict(zip(TICKERS + cols, se)),
            "pred": pd.Series(yhat, index=te.index)}


def bootstrap_mse_gain(panel, base, full, n_boot=2000, seed=0, universe="text_ok"):
    """Test-set MSE(base) − MSE(full), with a day-block bootstrap interval (resample test days)."""
    d = panel[panel[universe]]
    te = d[d.split == "test"]
    pb, pf = evaluate(panel, base, universe)["pred"], evaluate(panel, full, universe)["pred"]
    loss = pd.DataFrame({"day": te.day, "gain": (te.y - pb) ** 2 - (te.y - pf) ** 2})
    by_day = loss.groupby("day").gain.agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    k = len(by_day)
    draws = []
    for _ in range(n_boot):
        s = by_day.iloc[rng.integers(0, k, k)]
        draws.append(s["sum"].sum() / s["count"].sum())
    point = by_day["sum"].sum() / by_day["count"].sum()
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi, float(np.mean(np.array(draws) <= 0))


def earnings_flags(P, data=DATA):
    """earn_today: day t is an earnings-reaction day; earn_next: day t+1 is (scheduled, so known at t's close)."""
    e = pd.read_csv(data / "earnings.csv")
    e["ts"] = pd.to_datetime(e.earnings_datetime, utc=True).dt.tz_convert("America/New_York")
    days = np.sort(pd.read_csv(data / "prices.csv", parse_dates=["Date"]).query("ticker == 'SPY'").Date.unique())
    react = set()
    for _, r in e.iterrows():
        d = pd.Timestamp(r.ts.date())
        after_close = r.ts.hour * 60 + r.ts.minute >= 16 * 60
        i = np.searchsorted(days, np.datetime64(d), side="right" if after_close else "left")
        if i < len(days):
            react.add((r.ticker, pd.Timestamp(days[i])))
    P = P.sort_values(["ticker", "day"]).copy()
    nxt = {d: days[i + 1] for i, d in enumerate(days[:-1])}
    P["earn_today"] = [float((t, d) in react) for t, d in zip(P.ticker, P.day)]
    P["earn_next"] = [float((t, pd.Timestamp(nxt.get(np.datetime64(d), d))) in react) for t, d in zip(P.ticker, P.day)]
    return P
