"""Validity test A: is the judge's score stable when the two arguments swap places?

Takes the 200 tweets of the Mac v2 run (results/2026-10-18-v2-mlx-7b-4bit/results.csv), keeps the
bull and bear arguments exactly as generated, and asks the same judge question (0–100) with the
BEARISH argument shown first. LLM judges have a known position bias; if swapping the order moves
the score a lot, much of the debate's spread is noise, not the tweet.

    python validity_a_swap.py             → results/2026-10-19-validity-a-swap/{results.csv,summary.txt}
    python validity_a_swap.py --summary   → summary only, from an existing results.csv (no MLX needed)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pilot_v2 as v2

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "2026-10-18-v2-mlx-7b-4bit" / "results.csv"
OUT = HERE / "results" / "2026-10-19-validity-a-swap"
OUT.mkdir(parents=True, exist_ok=True)

JUDGE_SWAPPED = ("Stock: {ticker}\nTweet: {text}\n\n"
                 "Argument that the author is BEARISH:\n{bear}\n\n"
                 "Argument that the author is BULLISH:\n{bull}\n\n"
                 "Weigh both arguments against the tweet itself. {question}")

t0 = time.time()
if "--summary" in sys.argv:
    tw = pd.read_csv(OUT / "results.csv")
else:
    from mlx_lm import generate, load

    tw = pd.read_csv(SRC)
    model, tok = load("mlx-community/Qwen2.5-7B-Instruct-4bit")
    t0 = time.time()
    replies = []
    for r in tw.itertuples():
        prompt = JUDGE_SWAPPED.format(ticker=r.ticker, text=r.text, bull=r.bull_case, bear=r.bear_case,
                                      question=v2.NUMBER.format(ticker=r.ticker))
        msgs = [{"role": "system", "content": v2.SYSTEM}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        replies.append(generate(model, tok, prompt=text, max_tokens=8, verbose=False).strip())
    tw["c_debate_swap"] = [v2.parse_prob(x) for x in replies]
    tw["d_debate_swap"] = tw.c_debate_swap.map(v2.disagreement)
    tw[["row_id", "ticker", "has_view", "c_debate", "c_debate_swap", "d_debate", "d_debate_swap", "d_single"]].to_csv(
        OUT / "results.csv", index=False)


def block(df, label):
    a, b = df.c_debate, df.c_debate_swap
    return [f"{label} (n = {len(df)})",
            f"  Spearman c original vs swapped     {a.corr(b, method='spearman'):.2f}",
            f"  Spearman d original vs swapped     {df.d_debate.corr(df.d_debate_swap, method='spearman'):.2f}",
            f"  identical c                        {(a == b).mean():.0%}",
            f"  mean |Δc|                          {(a - b).abs().mean():.3f}",
            f"  side flips (one side of 0.5 to the other)  {((a > .5) & (b < .5) | (a < .5) & (b > .5)).mean():.0%}",
            f"  mean c original / swapped          {a.mean():.3f} / {b.mean():.3f}   (shift toward whichever side is shown last?)",
            f"  for reference, Spearman d_debate vs d_single  {df.d_debate.corr(df.d_single, method='spearman'):.2f}"]


L = [f"Judge order swap, Qwen2.5-7B-Instruct 4-bit (MLX), {len(tw)} tweets, {time.time() - t0:.0f}s", ""]
L += block(tw, "All tweets") + [""] + block(tw[tw.has_view], "Tweets with a view")
text = "\n".join(L)
(OUT / "summary.txt").write_text(text + "\n")
print(text)
