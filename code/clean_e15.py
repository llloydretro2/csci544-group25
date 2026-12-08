"""E15: clean the omermetinn tweets (Kaggle, CC0) with E13's rules and build the matching price data.

Same steps as clean_equinxx.py, in the same order, so the frozen E13 pipeline sees data prepared the same way:
  exact duplicates within ticker dropped → mojibake / HTML repaired → keep only tweets that mention the company →
  each tweet goes to the first trading day whose 4 PM ET close it precedes → near-duplicates within a stock-day
  dropped (keep = False); spam-like tweets (>= 5 cashtags), replies, multi-ticker tweets are flagged, not dropped.
Differences, all forced by the data:
  - GOOG and GOOGL tweets are one company: both map to GOOGL (prices: GOOGL), and a tweet tagged with both counts once.
  - Tweets run 2015-01-01 00:00 UTC … 2019-12-31 23:55 UTC, so the first trading day (2015-01-02, whose window opens
    2014-12-31 16:00 ET) and the last one the tweets reach (2020-01-02) are only partly covered: both are dropped.
  - created_at comes from post_date (Unix seconds, UTC).

    PYTHONPATH=<dir with yfinance> python clean_e15.py --raw ../data/raw/e15/extracted --out ../data/processed_e15

Writes (git-ignored): tweets_clean.csv, stock_day.csv, prices.csv, earnings.csv, cleaning_report.txt.
Prints coverage only — nothing about volatility (E15 must be pre-specified before anyone looks at the outcome).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from clean_equinxx import MANY_CASHTAGS, near_dup_key, repair

RELEVANT = {
    "AAPL": r"\$AAPL\b|Apple|iPhone", "AMZN": r"\$AMZN\b|Amazon", "MSFT": r"\$MSFT\b|Microsoft",
    "TSLA": r"\$TSLA\b|Tesla", "GOOGL": r"\$GOOGL?\b|Google|Alphabet",
}
PRICE_START, PRICE_END = "2014-10-01", "2020-02-29"
FIRST_DAY, LAST_DAY = "2015-01-05", "2019-12-31"      # fully covered trading days


def download_prices():
    frames = []
    for tk in list(RELEVANT) + ["SPY", "^VIX"]:
        df = yf.download(tk, start=PRICE_START, end=PRICE_END, auto_adjust=False, multi_level_index=False, progress=False)
        if df.empty:
            raise RuntimeError(f"yfinance returned no data for {tk}")
        df = df.reset_index().rename(columns={"Adj Close": "AdjClose"})
        df["ticker"] = tk
        frames.append(df[["Date", "ticker", "Open", "High", "Low", "Close", "AdjClose", "Volume"]])
    p = pd.concat(frames, ignore_index=True)
    p["Date"] = pd.to_datetime(p["Date"]).dt.tz_localize(None).dt.normalize()
    p = p.sort_values(["ticker", "Date"])
    p["log_return"] = p.groupby("ticker")["AdjClose"].transform(lambda s: np.log(s).diff())
    p["vol_parkinson"] = np.sqrt(np.log(p["High"] / p["Low"]) ** 2 / (4 * np.log(2)))
    return p


def download_earnings():
    rows = []
    for tk in RELEVANT:
        df = yf.Ticker(tk).get_earnings_dates(limit=100)
        if df is None or df.empty:
            continue
        df = df.reset_index().rename(columns={"Earnings Date": "earnings_datetime"})
        df["ticker"] = tk
        rows.append(df)
    e = pd.concat(rows, ignore_index=True)
    e["earnings_datetime"] = pd.to_datetime(e["earnings_datetime"], utc=True)
    keep = (e["earnings_datetime"] >= PRICE_START) & (e["earnings_datetime"] <= PRICE_END)
    return e[keep].sort_values(["ticker", "earnings_datetime"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../data/raw/e15/extracted")
    ap.add_argument("--out", default="../data/processed_e15")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    log = lambda msg: (print(msg, flush=True), report.append(msg))

    # ---------------- prices ----------------
    prices = download_prices()
    prices.to_csv(out / "prices.csv", index=False)
    days = pd.DatetimeIndex(sorted(prices.loc[prices.ticker == "SPY", "Date"].unique()))
    cover = prices.groupby("ticker").Date.agg(["min", "max", "size"])
    log(f"prices: {len(prices)} rows, {prices.ticker.nunique()} series, {days.min().date()} … {days.max().date()}")
    log(cover.to_string())
    win = days[(days >= FIRST_DAY) & (days <= LAST_DAY)]
    missing = {tk: int(len(win.difference(pd.DatetimeIndex(g.Date)))) for tk, g in prices.groupby("ticker")}
    log(f"trading days in the tweet window: {len(win)}; missing price rows per series: {missing}")

    # ---------------- tweets ----------------
    raw_dir = Path(args.raw)
    tw = pd.read_csv(raw_dir / "Tweet.csv", dtype={"tweet_id": "int64"})
    ct = pd.read_csv(raw_dir / "Company_Tweet.csv", dtype={"tweet_id": "int64"})
    log(f"raw: {len(tw)} tweets, {len(ct)} tweet–ticker rows")
    ct["ticker"] = ct.ticker_symbol.replace({"GOOG": "GOOGL"})
    ct = ct.drop_duplicates(["tweet_id", "ticker"])
    t = ct.merge(tw, on="tweet_id", how="inner").rename(columns={"body": "text_raw"})
    t["text_raw"] = t.text_raw.fillna("").astype(str)
    log(f"tweet–company rows (GOOG + GOOGL merged): {len(t)}  {t.ticker.value_counts().to_dict()}")
    t = t.drop_duplicates(["text_raw", "ticker"])
    log(f"after exact duplicates within ticker: {len(t)}")

    t["text"] = t.text_raw.map(repair)
    t["text_repaired"] = t.text != t.text_raw
    t["relevant"] = [bool(re.search(RELEVANT[s], x, re.I)) for s, x in zip(t.ticker, t.text)]
    t = t[t.relevant].drop(columns="relevant")
    log(f"mention the company: {len(t)}  (text repaired in {t.text_repaired.mean():.1%})")

    t["created_at"] = pd.to_datetime(t.post_date, unit="s", utc=True)
    local = t.created_at.dt.tz_convert("America/New_York").dt.tz_localize(None)
    candidate = local.dt.normalize() + pd.to_timedelta((local.dt.hour >= 16).astype(int), unit="D")
    pos = days.searchsorted(pd.DatetimeIndex(candidate))
    t = t[pos < len(days)].copy()
    t["trading_day"] = days[pos[pos < len(days)]]
    n0 = len(t)
    t = t[(t.trading_day >= FIRST_DAY) & (t.trading_day <= LAST_DAY)].copy()
    log(f"assigned to a fully covered trading day ({FIRST_DAY} … {LAST_DAY}): {len(t)} (dropped {n0 - len(t)})")

    t["text_model"] = t.text.str.replace(r"https?://\S+", "[URL]", regex=True)
    t["n_cashtags"] = t.text.str.count(r"\$[A-Za-z]{1,5}\b")
    t["many_cashtags"] = t.n_cashtags >= MANY_CASHTAGS
    t["is_reply"] = t.text.str.startswith("@")
    t["n_words"] = t.text.str.split().str.len()
    t["multi_ticker"] = t.groupby("text_raw").ticker.transform("nunique") > 1
    t["dup_key"] = t.text.map(near_dup_key)
    t["template_count"] = t.groupby("dup_key").dup_key.transform("size")
    t = t.sort_values(["created_at", "tweet_id"])
    t["dup_in_stock_day"] = t.duplicated(["ticker", "trading_day", "dup_key"], keep="first")
    t["keep"] = ~t.dup_in_stock_day
    log(f"near-duplicates within a stock-day (keep = False): {t.dup_in_stock_day.sum()}")
    k = t[t.keep]
    log(f"flags among kept — many_cashtags: {k.many_cashtags.mean():.1%}, multi_ticker: {k.multi_ticker.mean():.1%}, "
        f"reply: {k.is_reply.mean():.1%}, template seen ≥5×: {(k.template_count >= 5).mean():.1%}, "
        f"≤ 5 words: {(k.n_words <= 5).mean():.1%}")

    cols = ["tweet_id", "ticker", "trading_day", "created_at", "writer", "text", "text_model", "text_raw",
            "text_repaired", "n_cashtags", "many_cashtags", "is_reply", "n_words", "multi_ticker", "template_count",
            "dup_in_stock_day", "keep"]
    t[cols].to_csv(out / "tweets_clean.csv", index=False)

    # ---------------- stock-day table ----------------
    grid = pd.MultiIndex.from_product([list(RELEVANT), win], names=["ticker", "trading_day"])
    sd = pd.DataFrame(index=grid)
    sd["n_relevant"] = t.groupby(["ticker", "trading_day"]).size()
    sd["n_keep"] = k.groupby(["ticker", "trading_day"]).size()
    sd["n_keep_no_spam"] = k[~k.many_cashtags].groupby(["ticker", "trading_day"]).size()
    sd = sd.fillna(0).astype(int).reset_index()
    sd.to_csv(out / "stock_day.csv", index=False)
    for kk in (5, 10, 30, 100):
        log(f"stock-days with ≥{kk} kept tweets: {(sd.n_keep >= kk).sum()} of {len(sd)}")
    log(sd.groupby("ticker").n_keep.agg(["sum", "median", "min", lambda s: (s >= 5).sum()])
          .set_axis(["kept tweets", "median/day", "min/day", "days ≥5"], axis=1).to_string())

    # ---------------- earnings ----------------
    earnings = download_earnings()
    earnings.to_csv(out / "earnings.csv", index=False)
    yrs = earnings.assign(y=earnings.earnings_datetime.dt.year).groupby(["ticker", "y"]).size().unstack(fill_value=0)
    log(f"earnings events in price window: {len(earnings)}\n{yrs.to_string()}")

    (out / "cleaning_report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
