"""Draw the 500-tweet sample for pilot v2, locally, from the cleaned data.

Unlike the v1 pilot (which re-downloaded the raw mirror on the GPU node), v2 samples from
../../data/processed/tweets_clean.csv, so the tweets are exactly the ones the volatility
regression will use: kept tweets on stock-days with at least 10 kept tweets.
Stratified by ticker (about 83 each) so TSLA does not dominate.

    python make_v2_sample.py            → v2_sample.csv next to this file (upload it to CARC)
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data" / "processed"
N, SEED = 500, 0

t = pd.read_csv(DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep"])
sd = pd.read_csv(DATA / "stock_day.csv")
days = sd.loc[sd.n_keep >= 10, ["ticker", "trading_day"]]
t = t[t.keep].merge(days, on=["ticker", "trading_day"])
t["row_id"] = range(len(t))

per = N // t.ticker.nunique()
picked = t.groupby("ticker", group_keys=False).sample(n=per, random_state=SEED)
rest = t.drop(picked.index).sample(N - len(picked), random_state=SEED)
out = pd.concat([picked, rest]).sort_values(["ticker", "trading_day", "created_at"])
out = out.rename(columns={"text_model": "text"})[["row_id", "ticker", "trading_day", "created_at", "text"]]
out.to_csv(HERE / "v2_sample.csv", index=False)
print(len(out), out.ticker.value_counts().to_dict(), "stock-days:", out.groupby(["ticker", "trading_day"]).ngroups)
