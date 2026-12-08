"""Validity test B: extreme-groups check — is debate disagreement higher before volatility surprises?

Design (training period only; the held-out test days stay untouched for the real evaluation):
  1. Fit the strong baseline B2 (ticker FE + log σ_t + HAR weekly/monthly + log VIX + log(1+tweets))
     on the training stock-days of the text universe (≥ 10 kept tweets); see ../analysis/panel.py.
  2. Residual = actual − predicted next-day log volatility: the part of tomorrow's volatility
     that past volatility, VIX and tweet volume did not anticipate.
  3. Per ticker, take the 5 stock-days with the largest residual ("high surprise") and the 5 with the
     smallest ("low surprise"): 30 vs 30, balanced across the six tickers.
  4. For each stock-day, 8 kept tweets (seed 0). Per tweet, 6 calls with the same model:
     has_view, single 0–100, bull case, bear case, judge 0–100, and the judge again with the two
     arguments in swapped order (test A found the judge favours whichever argument comes first by
     about 0.07 in c; averaging the two orders cancels that). Prompts from pilot_v2.py.
The comparison and statistics are in validity_b_analyze.py, which also brings in FinBERT.

    python validity_b_extremes.py      → results/2026-10-19-validity-b-extremes/{selection.csv,tweets.csv,raw.jsonl}
Resumable: finished tweets are appended to raw.jsonl and skipped on restart.
Tweets run round-robin across the 60 stock-days (every day's 1st tweet, then every day's 2nd, …), so a
run stopped early still has the same number of tweets on every day. `--minutes N` stops after N minutes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
from panel import DATA, build_panel, fit, predict  # noqa: E402

import pilot_v2 as v2  # noqa: E402

OUT = HERE / "results" / "2026-10-19-validity-b-extremes"
OUT.mkdir(parents=True, exist_ok=True)
K_PER_TICKER, TWEETS_PER_DAY = 5, 8
JUDGE_SWAPPED = ("Stock: {ticker}\nTweet: {text}\n\n"
                 "Argument that the author is BEARISH:\n{bear}\n\n"
                 "Argument that the author is BULLISH:\n{bull}\n\n"
                 "Weigh both arguments against the tweet itself. {question}")
B2 = ["lvol", "lvol_w", "lvol_m", "lvix", "ln_n"]


def select():
    panel, cut = build_panel()
    tr = panel[panel.text_ok & (panel.split == "train")].copy()
    beta, _ = fit(tr, B2)
    tr["resid"] = tr.y - predict(tr, B2, beta)
    hi = tr.groupby("ticker", group_keys=False).apply(lambda g: g.nlargest(K_PER_TICKER, "resid")).assign(group="high")
    lo = tr.groupby("ticker", group_keys=False).apply(lambda g: g.nsmallest(K_PER_TICKER, "resid")).assign(group="low")
    sel = pd.concat([hi, lo])[["ticker", "day", "group", "resid", "y", "lvol", "n_keep"]]
    sel["trading_day"] = sel.day.dt.strftime("%Y-%m-%d")

    t = pd.read_csv(DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep"])
    t = t[t.keep].merge(sel[["ticker", "trading_day", "group"]], on=["ticker", "trading_day"])
    t = t.groupby(["ticker", "trading_day"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), TWEETS_PER_DAY), random_state=0))
    t = t.rename(columns={"text_model": "text"}).reset_index(drop=True)
    t["tid"] = range(len(t))
    sel.drop(columns="day").to_csv(OUT / "selection.csv", index=False)
    t[["tid", "ticker", "trading_day", "group", "created_at", "text"]].to_csv(OUT / "tweets.csv", index=False)
    return t


def main():
    from mlx_lm import generate, load

    tw = pd.read_csv(OUT / "tweets.csv") if (OUT / "tweets.csv").exists() else select()
    tw["k"] = tw.groupby(["ticker", "trading_day"]).cumcount()
    tw = tw.sort_values(["k", "ticker", "trading_day"])
    budget = float(sys.argv[sys.argv.index("--minutes") + 1]) * 60 if "--minutes" in sys.argv else float("inf")
    raw_path = OUT / "raw.jsonl"
    done = {json.loads(l)["tid"] for l in raw_path.read_text().splitlines()} if raw_path.exists() else set()
    print(f"{len(tw)} tweets on {tw.groupby(['ticker', 'trading_day']).ngroups} stock-days; {len(done)} done", flush=True)

    model, tok = load("mlx-community/Qwen2.5-7B-Instruct-4bit")

    def call(prompt, max_tokens=8):
        msgs = [{"role": "system", "content": v2.SYSTEM}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return generate(model, tok, prompt=text, max_tokens=max_tokens, verbose=False).strip()

    t0 = time.time()
    with raw_path.open("a") as f:
        for r in tw.itertuples():
            if r.tid in done:
                continue
            if time.time() - t0 > budget:
                print("time budget reached", flush=True)
                break
            ask = lambda q: v2.ASK.format(ticker=r.ticker, text=r.text, question=q.format(ticker=r.ticker))
            rec = {"tid": int(r.tid), "view": call(ask(v2.VIEW)), "single": call(ask(v2.NUMBER)),
                   "bull": call(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bullish"), 160),
                   "bear": call(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bearish"), 160)}
            rec["debate"] = call(v2.JUDGE.format(ticker=r.ticker, text=r.text, bull=rec["bull"], bear=rec["bear"],
                                                 question=v2.NUMBER.format(ticker=r.ticker)))
            rec["debate_swap"] = call(JUDGE_SWAPPED.format(ticker=r.ticker, text=r.text, bull=rec["bull"],
                                                           bear=rec["bear"], question=v2.NUMBER.format(ticker=r.ticker)))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done.add(rec["tid"])
            if len(done) % 20 == 0:
                print(f"  {len(done)}/{len(tw)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
