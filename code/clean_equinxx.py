"""Clean the equinxx tweets for the six usable tickers and build the matching price data.

Tweets: the public HuggingFace mirror of Kaggle "equinxx/stock-tweets-for-sentiment-analysis-and-prediction" (CC0).
Prices: yfinance daily bars for the six tickers, SPY and ^VIX, padded beyond the tweet window so that
the first tweet day has lagged features and the last tweet day has a next-day target.

Run:   python clean_equinxx.py --out ../data/processed          (needs pandas, numpy, yfinance)

Writes (all git-ignored under data/):
  tweets_clean.csv   one row per (tweet, ticker): repaired text, trading day, quality flags, keep
  stock_day.csv      per ticker × trading day: tweet counts before / after cleaning
  prices.csv         per ticker × trading day: OHLCV, log return, Parkinson volatility (incl. SPY, ^VIX)
  earnings.csv       earnings dates with EPS estimate / actual / surprise
  cleaning_report.txt

Why each step exists is in ../topic/2026-10-13-equinxx-data-profile.md §1 and §9.
"""
import argparse
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

MIRROR = ("https://huggingface.co/datasets/khaihernlow/"
          "stock-tweets-for-sentiment-analysis-and-prediction/resolve/main/data/stock_tweets.jsonl")

# The six tickers with enough relevant daily tweets. PG and MSFT are copies of AMZN, TSM is an esports team.
RELEVANT = {
    "TSLA": r"\$TSLA\b|Tesla", "AAPL": r"\$AAPL\b|Apple|iPhone",
    "AMZN": r"\$AMZN\b|Amazon", "NIO": r"\$NIO\b|\bNIO\b",
    "META": r"\$META\b|\$FB\b|Facebook|\bMeta\b", "AMD": r"\$AMD\b|\bAMD\b",
}
PRICE_START, PRICE_END = "2021-08-01", "2022-10-31"   # tweets run 2021-09-30 … 2022-09-29
MANY_CASHTAGS = 5


def repair(text):
    """Undo UTF-8 text that was stored as Latin-1 ('Itâ\\x80\\x99s' → 'It’s', emoji restored), then HTML entities."""
    try:
        text = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass  # already clean, or contains characters outside Latin-1
    return html.unescape(text)


def near_dup_key(text):
    """Lower-case, drop links, collapse numbers and spaces: catches template spam like 'will triple in 3 / in 5'."""
    t = re.sub(r"https?://\S+", "", text.lower())
    t = re.sub(r"\d+", "0", t)
    return re.sub(r"\s+", " ", t).strip()


def download_prices():
    frames = []
    for tk in list(RELEVANT) + ["SPY", "^VIX"]:
        df = yf.download(tk, start=PRICE_START, end=PRICE_END, auto_adjust=False,
                         multi_level_index=False, progress=False)
        if df.empty:
            raise RuntimeError(f"yfinance returned no data for {tk}")
        df = df.reset_index().rename(columns={"Adj Close": "AdjClose"})
        df["ticker"] = tk
        frames.append(df[["Date", "ticker", "Open", "High", "Low", "Close", "AdjClose", "Volume"]])
    p = pd.concat(frames, ignore_index=True)
    p["Date"] = pd.to_datetime(p["Date"]).dt.tz_localize(None).dt.normalize()
    p = p.sort_values(["ticker", "Date"])
    p["log_return"] = p.groupby("ticker")["AdjClose"].transform(lambda s: np.log(s).diff())
    # Parkinson range estimator: daily volatility from the high/low range (split-invariant)
    p["vol_parkinson"] = np.sqrt(np.log(p["High"] / p["Low"]) ** 2 / (4 * np.log(2)))
    return p


def download_earnings():
    rows = []
    for tk in RELEVANT:
        df = yf.Ticker(tk).get_earnings_dates(limit=40)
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
    ap.add_argument("--out", default="../data/processed")
    ap.add_argument("--tweets", default=MIRROR, help="path or URL of stock_tweets.jsonl")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    log = lambda msg: (print(msg, flush=True), report.append(msg))

    # ---------------- prices ----------------
    prices = download_prices()
    prices.to_csv(out / "prices.csv", index=False)
    days = pd.DatetimeIndex(sorted(prices.loc[prices.ticker == "SPY", "Date"].unique()))  # NYSE trading days
    log(f"prices: {len(prices)} rows, {prices.ticker.nunique()} series, {days.min().date()} … {days.max().date()}")

    # ---------------- tweets ----------------
    raw = pd.read_json(args.tweets, lines=True)
    log(f"raw tweets: {len(raw)} rows")
    t = raw.rename(columns={"Date": "created_at", "Tweet": "text_raw", "Stock Name": "ticker",
                            "Company Name": "company"})
    t = t[t.ticker.isin(RELEVANT)].copy()
    log(f"six tickers: {len(t)} rows")
    t = t.drop_duplicates(["text_raw", "ticker"])
    log(f"after exact duplicates within ticker: {len(t)}")

    t["text"] = t.text_raw.map(repair)
    t["text_repaired"] = t.text != t.text_raw
    t["relevant"] = [bool(re.search(RELEVANT[s], x, re.I)) for s, x in zip(t.ticker, t.text)]
    t = t[t.relevant].drop(columns="relevant")
    log(f"mention the company: {len(t)}  (text repaired — garbled characters or HTML entities — in {t.text_repaired.mean():.1%})")

    # A tweet belongs to the first trading day whose 4 PM ET close it precedes.
    t["created_at"] = pd.to_datetime(t.created_at, utc=True)
    local = t.created_at.dt.tz_convert("America/New_York").dt.tz_localize(None)
    candidate = local.dt.normalize() + pd.to_timedelta((local.dt.hour >= 16).astype(int), unit="D")
    pos = days.searchsorted(pd.DatetimeIndex(candidate))
    t = t[pos < len(days)].copy()
    t["trading_day"] = days[pos[pos < len(days)]]

    # Quality flags — flagged, not silently dropped, so analyses can run with and without them.
    t["text_model"] = t.text.str.replace(r"https?://\S+", "[URL]", regex=True)
    t["n_cashtags"] = t.text.str.count(r"\$[A-Za-z]{1,5}\b")
    t["many_cashtags"] = t.n_cashtags >= MANY_CASHTAGS
    t["is_reply"] = t.text.str.startswith("@")
    t["n_words"] = t.text.str.split().str.len()
    t["multi_ticker"] = t.groupby("text_raw").ticker.transform("nunique") > 1
    t["dup_key"] = t.text.map(near_dup_key)
    t["template_count"] = t.groupby("dup_key").dup_key.transform("size")      # same text across all days
    t = t.sort_values("created_at")
    t["dup_in_stock_day"] = t.duplicated(["ticker", "trading_day", "dup_key"], keep="first")
    t["keep"] = ~t.dup_in_stock_day
    log(f"near-duplicates within a stock-day (dropped via keep=False): {t.dup_in_stock_day.sum()}")
    log(f"flags — many_cashtags: {t.many_cashtags.mean():.1%}, multi_ticker: {t.multi_ticker.mean():.1%}, "
        f"reply: {t.is_reply.mean():.1%}, template seen ≥5×: {(t.template_count >= 5).mean():.1%}")

    cols = ["ticker", "trading_day", "created_at", "text", "text_model", "text_raw", "text_repaired",
            "n_cashtags", "many_cashtags", "is_reply", "n_words", "multi_ticker", "template_count",
            "dup_in_stock_day", "keep"]
    t[cols].to_csv(out / "tweets_clean.csv", index=False)

    # ---------------- stock-day table ----------------
    grid = pd.MultiIndex.from_product([list(RELEVANT), days[(days >= "2021-09-30") & (days <= "2022-09-30")]],
                                      names=["ticker", "trading_day"])
    sd = pd.DataFrame(index=grid)
    sd["n_relevant"] = t.groupby(["ticker", "trading_day"]).size()
    sd["n_keep"] = t[t.keep].groupby(["ticker", "trading_day"]).size()
    sd["n_keep_no_spam"] = t[t.keep & ~t.many_cashtags].groupby(["ticker", "trading_day"]).size()
    sd = sd.fillna(0).astype(int).reset_index()
    sd.to_csv(out / "stock_day.csv", index=False)
    for k in (5, 10, 20):
        log(f"stock-days with ≥{k} kept tweets: {(sd.n_keep >= k).sum()}")
    log(sd.groupby("ticker").n_keep.agg(["sum", lambda s: (s >= 10).sum(), "median"])
          .set_axis(["kept tweets", "days ≥10", "median/day"], axis=1).to_string())

    # ---------------- earnings ----------------
    earnings = download_earnings()
    earnings.to_csv(out / "earnings.csv", index=False)
    log(f"earnings events in price window: {len(earnings)}")

    (out / "cleaning_report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
