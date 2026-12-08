"""Profile the equinxx tweet + price data for the disagreement -> volatility direction.

Downloads the public HuggingFace mirror of the Kaggle dataset
"equinxx/stock-tweets-for-sentiment-analysis-and-prediction" (CC0) and prints:
  1. tweet counts per ticker, and data-quality checks (duplicated tickers, off-topic tweets)
  2. relevant tweets per stock x trading day
  3. daily volatility from OHLC prices, its persistence, and a tweet-volume baseline

Run:  python profile_equinxx.py            (needs pandas, numpy; writes nothing to disk)
"""
import re

import numpy as np
import pandas as pd

MIRROR = ("https://huggingface.co/datasets/khaihernlow/"
          "stock-tweets-for-sentiment-analysis-and-prediction/resolve/main/data/")

# Ticker -> pattern a tweet must match to count as being about that company.
RELEVANT = {
    "TSLA": r"\$TSLA\b|Tesla", "AAPL": r"\$AAPL\b|Apple|iPhone",
    "AMZN": r"\$AMZN\b|Amazon", "NIO": r"\$NIO\b|\bNIO\b",
    "META": r"\$META\b|\$FB\b|Facebook|\bMeta\b", "AMD": r"\$AMD\b|\bAMD\b",
    "NFLX": r"\$NFLX\b|Netflix", "GOOG": r"\$GOOGL?\b|Google|Alphabet",
    "PYPL": r"\$PYPL\b|PayPal", "DIS": r"\$DIS\b|Disney",
}

tweets = pd.read_json(MIRROR + "stock_tweets.jsonl", lines=True)
prices = pd.read_json(MIRROR + "stock_yfinance_data.jsonl", lines=True)
tweets["Date"] = pd.to_datetime(tweets["Date"], utc=True)
prices["Date"] = pd.to_datetime(prices["Date"])

# --- 1. counts and data-quality checks ---------------------------------------
print(f"tweets: {len(tweets)} rows, {tweets.Tweet.nunique()} unique texts, "
      f"{tweets['Stock Name'].nunique()} tickers")
print(tweets["Stock Name"].value_counts().to_string())

by_ticker = {k: set(v) for k, v in tweets.groupby("Stock Name")["Tweet"]}
for a, b in [("AMZN", "PG"), ("AMZN", "MSFT")]:
    print(f"{a} vs {b}: {len(by_ticker[a] & by_ticker[b])} shared of "
          f"{len(by_ticker[a])} / {len(by_ticker[b])}")
tsm = tweets[tweets["Stock Name"] == "TSM"].Tweet
print(f"TSM tweets mentioning $TSM/TSMC/Taiwan Semi: "
      f"{tsm.str.contains(r'\$TSM\b|TSMC|Taiwan Semi', case=False).mean():.1%}")

# --- 2. relevant tweets per stock x trading day --------------------------------
tweets = tweets.drop_duplicates(["Tweet", "Stock Name"])
tweets = tweets[tweets["Stock Name"].isin(RELEVANT)].copy()
tweets = tweets[[bool(re.search(RELEVANT[s], tw, re.I))
                 for s, tw in zip(tweets["Stock Name"], tweets.Tweet)]]

# A tweet belongs to the first trading day whose 4 PM ET close it precedes.
days = pd.DatetimeIndex(sorted(prices.Date.unique()))
local = tweets.Date.dt.tz_convert("America/New_York").dt.tz_localize(None)
candidate = local.dt.normalize() + pd.to_timedelta((local.dt.hour >= 16).astype(int), unit="D")
pos = days.searchsorted(pd.DatetimeIndex(candidate))
keep = pos < len(days)
tweets = tweets[keep].copy()
tweets["tday"] = days[pos[keep]]

grid = pd.MultiIndex.from_product([list(RELEVANT), days], names=["Stock Name", "Date"])
counts = tweets.groupby(["Stock Name", "tday"]).size().reindex(grid, fill_value=0)
summary = counts.groupby(level=0).agg(
    relevant="sum", days_ge5=lambda s: (s >= 5).sum(),
    days_ge10=lambda s: (s >= 10).sum(), median="median")
print(summary.sort_values("relevant", ascending=False).to_string())
for k in (5, 10, 20):
    print(f"stock-days with >= {k} relevant tweets: {(counts >= k).sum()}")

# --- 3. volatility from prices ---------------------------------------------------
prices = prices[prices["Stock Name"].isin(RELEVANT)].sort_values(["Stock Name", "Date"])
# Parkinson range estimator: daily volatility from the high/low range.
prices["vol"] = np.sqrt(np.log(prices.High / prices.Low) ** 2 / (4 * np.log(2)))
prices["log_vol"] = np.log(prices.vol)
prices["log_vol_lag"] = prices.groupby("Stock Name")["log_vol"].shift(1)

panel = prices.merge(counts.rename("n").reset_index(), on=["Stock Name", "Date"], how="left")
# Tweets up to the close of day t-1 are used to predict volatility on day t.
panel["log_n_prev"] = np.log1p(panel.groupby("Stock Name")["n"].shift(1))
panel = panel.dropna(subset=["log_vol_lag", "log_n_prev"])
print(f"corr(log vol today, log vol yesterday): "
      f"{panel[['log_vol', 'log_vol_lag']].corr().iloc[0, 1]:.3f}")


def r_squared(columns):
    X = np.column_stack([np.ones(len(panel))] + [panel[c] for c in columns])
    y = panel.log_vol.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


print(f"R^2, yesterday's volatility only:        {r_squared(['log_vol_lag']):.3f}")
print(f"R^2, + yesterday's relevant tweet count: {r_squared(['log_vol_lag', 'log_n_prev']):.3f}")

# --- 4. market-wide control: VIX (CBOE, free) on the six usable tickers --------
SIX = ["TSLA", "AAPL", "AMZN", "NIO", "META", "AMD"]
vix = pd.read_csv("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv")
vix["Date"] = pd.to_datetime(vix.DATE, format="%m/%d/%Y")
six = panel[panel["Stock Name"].isin(SIX)].merge(vix[["Date", "CLOSE"]], on="Date", how="left")
six = six.sort_values(["Stock Name", "Date"])
six["log_vix_lag"] = np.log(six.groupby("Stock Name")["CLOSE"].shift(1))
six = six.dropna(subset=["log_vix_lag"])
ticker_fe = pd.get_dummies(six["Stock Name"], drop_first=True, dtype=float).to_numpy()


def r_squared_six(columns):
    X = np.column_stack([np.ones(len(six)), ticker_fe] + [six[c] for c in columns])
    y = six.log_vol.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


print(f"six tickers, n = {len(six)}, all with ticker fixed effects")
print(f"R^2, yesterday's volatility:                 {r_squared_six(['log_vol_lag']):.3f}")
print(f"R^2, + yesterday's VIX:                      {r_squared_six(['log_vol_lag', 'log_vix_lag']):.3f}")
print(f"R^2, + yesterday's relevant tweet count:     "
      f"{r_squared_six(['log_vol_lag', 'log_vix_lag', 'log_n_prev']):.3f}")
