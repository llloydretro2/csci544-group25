"""Direction 2 pilot: does a local 7B model's bull/bear debate produce disagreement scores that vary?

For a stratified sample of relevant equinxx tweets (six usable tickers), measure how contested
each tweet is in three ways, all with the same model:

  single   one call: "probability this tweet is bullish, 0–100"           (+ a one-word variant read from token probabilities)
  vote3    the same question sampled 3 times at temperature 1.0          (spread of the 3 answers)
  debate   bull agent + bear agent (3 sentences each) → judge, 0–100     (+ a one-word judge variant)

For a bullish probability c in [0, 1], disagreement d = 1 − |2c − 1|: 1 when c = 0.5, 0 when c is 0 or 1.

The question this pilot answers: are the debate's d values spread out (useful), or nearly constant (the
direction's main risk)? It also records token counts and wall time, to size the full run.

Run on a GPU node via pilot.job. Writes pilot_results.csv and summary.txt to --out.
"""
import argparse
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from vllm import LLM, SamplingParams

MIRROR = ("https://huggingface.co/datasets/khaihernlow/"
          "stock-tweets-for-sentiment-analysis-and-prediction/resolve/main/data/stock_tweets.jsonl")

# Same relevance filter as ../profile_equinxx.py: a tweet counts only if it names the company.
RELEVANT = {
    "TSLA": r"\$TSLA\b|Tesla", "AAPL": r"\$AAPL\b|Apple|iPhone",
    "AMZN": r"\$AMZN\b|Amazon", "NIO": r"\$NIO\b|\bNIO\b",
    "META": r"\$META\b|\$FB\b|Facebook|\bMeta\b", "AMD": r"\$AMD\b|\bAMD\b",
}

SYSTEM = "You are a careful financial analyst. You read one tweet about one stock at a time."

ASK_NUMBER = ("Stock: {ticker}\nTweet: {text}\n\n"
              "From the author's point of view, how likely is it that this tweet is bullish on {ticker} "
              "(expects it to go up) rather than bearish? Reply with only an integer from 0 to 100, where "
              "100 = clearly bullish, 0 = clearly bearish, and 50 = no clear lean.")
# Lowercase on purpose: Qwen splits "Bullish" into "B"+"ull"+"ish" but "Bearish" into "Bear"+"ish", so the first
# token can't tell them apart fairly; "bullish" → "bull"+"ish" and "bearish" → "bear"+"ish" can.
ASK_WORD = ("Stock: {ticker}\nTweet: {text}\n\n"
            "Is the author bullish or bearish on {ticker}? Answer with exactly one lowercase word: bullish or bearish.")
ASK_CASE = ("Stock: {ticker}\nTweet: {text}\n\n"
            "Make the strongest possible case, in at most three sentences, that this tweet shows the author is "
            "{side} on {ticker}. Argue only that side.")
JUDGE = ("Stock: {ticker}\nTweet: {text}\n\n"
         "Argument that the author is BULLISH:\n{bull}\n\n"
         "Argument that the author is BEARISH:\n{bear}\n\n"
         "Weigh both arguments against the tweet itself. {question}")
JUDGE_NUMBER = ("How likely is it that the author is bullish on {ticker} rather than bearish? Reply with only an "
                "integer from 0 to 100, where 100 = clearly bullish, 0 = clearly bearish, and 50 = no clear lean.")
JUDGE_WORD = "Is the author bullish or bearish on {ticker}? Answer with exactly one lowercase word: bullish or bearish."


def chat(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def parse_prob(text):
    """First integer 0–100 in the reply, as a probability; NaN if there is none."""
    m = re.search(r"\b(\d{1,3})\b", text)
    if not m:
        return math.nan
    return min(int(m.group(1)), 100) / 100


def word_prob(completion):
    """P(bullish) from the first generated token's top logprobs, renormalised over Bull* vs Bear*."""
    if not completion.logprobs:
        return math.nan
    bull = bear = 0.0
    for lp in completion.logprobs[0].values():
        tok = (lp.decoded_token or "").strip().lower()
        if tok.startswith("bull"):
            bull += math.exp(lp.logprob)
        elif tok.startswith("bear"):
            bear += math.exp(lp.logprob)
    return bull / (bull + bear) if bull + bear > 0 else math.nan


def disagreement(c):
    return 1 - abs(2 * c - 1)


def sample_tweets(n, seed):
    df = pd.read_json(MIRROR, lines=True)
    df = df.drop_duplicates(["Tweet", "Stock Name"])
    df = df[df["Stock Name"].isin(RELEVANT)]
    df = df[[bool(re.search(RELEVANT[s], t, re.I)) for s, t in zip(df["Stock Name"], df.Tweet)]]
    per = n // len(RELEVANT)
    picked = pd.concat([g.sample(min(per, len(g)), random_state=seed) for _, g in df.groupby("Stock Name")])
    rest = df.drop(picked.index).sample(n - len(picked), random_state=seed)
    out = pd.concat([picked, rest]).rename(columns={"Stock Name": "ticker", "Tweet": "text", "Date": "date"})
    return out[["date", "ticker", "text"]].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-tweets", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tw = sample_tweets(args.n_tweets, args.seed)
    print(f"sampled {len(tw)} tweets:", tw.ticker.value_counts().to_dict(), flush=True)

    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=args.seed)
    t_load = time.time() - t0

    greedy_num = SamplingParams(temperature=0, max_tokens=8)
    greedy_word = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    vote = SamplingParams(n=3, temperature=1.0, max_tokens=8, seed=args.seed)
    case = SamplingParams(temperature=0, max_tokens=160)

    fill = lambda tpl, r, **kw: tpl.format(ticker=r.ticker, text=r.text, **kw)
    rows = list(tw.itertuples())
    usage = {"prompt": 0, "completion": 0, "calls": 0}

    def run(prompts, params):
        res = llm.chat([chat(p) for p in prompts], params, use_tqdm=False)
        for r in res:
            usage["prompt"] += len(r.prompt_token_ids) * len(r.outputs)
            usage["completion"] += sum(len(o.token_ids) for o in r.outputs)
            usage["calls"] += len(r.outputs)
        return res

    t1 = time.time()
    single = run([fill(ASK_NUMBER, r) for r in rows], greedy_num)
    single_w = run([fill(ASK_WORD, r) for r in rows], greedy_word)
    votes = run([fill(ASK_NUMBER, r) for r in rows], vote)
    bulls = run([fill(ASK_CASE, r, side="bullish") for r in rows], case)
    bears = run([fill(ASK_CASE, r, side="bearish") for r in rows], case)
    bull_txt = [o.outputs[0].text.strip() for o in bulls]
    bear_txt = [o.outputs[0].text.strip() for o in bears]
    judge = run([fill(JUDGE, r, bull=b, bear=e, question=JUDGE_NUMBER.format(ticker=r.ticker))
                 for r, b, e in zip(rows, bull_txt, bear_txt)], greedy_num)
    judge_w = run([fill(JUDGE, r, bull=b, bear=e, question=JUDGE_WORD.format(ticker=r.ticker))
                   for r, b, e in zip(rows, bull_txt, bear_txt)], greedy_word)
    t_gen = time.time() - t1

    tw["c_single"] = [parse_prob(o.outputs[0].text) for o in single]
    tw["c_single_word"] = [word_prob(o.outputs[0]) for o in single_w]
    vote_c = [[parse_prob(x.text) for x in o.outputs] for o in votes]
    tw["c_vote_mean"] = [np.nanmean(v) if not all(map(math.isnan, v)) else math.nan for v in vote_c]
    tw["vote_spread"] = [np.nanstd(v) if not all(map(math.isnan, v)) else math.nan for v in vote_c]
    tw["c_debate"] = [parse_prob(o.outputs[0].text) for o in judge]
    tw["c_debate_word"] = [word_prob(o.outputs[0]) for o in judge_w]
    for col in ["c_single", "c_single_word", "c_vote_mean", "c_debate", "c_debate_word"]:
        tw["d" + col[1:]] = tw[col].map(disagreement)
    tw["bull_case"], tw["bear_case"] = bull_txt, bear_txt
    tw.to_csv(out / "pilot_results.csv", index=False)

    # ---------- summary ----------
    lines = [f"model {args.model} | tweets {len(tw)} | load {t_load:.0f}s | generation {t_gen:.0f}s",
             f"calls {usage['calls']} | prompt tokens {usage['prompt']} | completion tokens {usage['completion']}",
             f"per tweet: {usage['calls'] / len(tw):.1f} calls, {usage['prompt'] / len(tw):.0f} prompt + "
             f"{usage['completion'] / len(tw):.0f} completion tokens",
             ""]
    dcols = ["d_single", "d_single_word", "d_vote_mean", "d_debate", "d_debate_word"]
    lines.append(f"{'measure':16s} {'parsed':>6s} {'mean d':>7s} {'std d':>6s} {'d>=0.5':>7s}   histogram of d (0–.2–.4–.6–.8–1)")
    for col in dcols + ["vote_spread"]:
        x = tw[col].dropna()
        hist = [int(h) for h in np.histogram(x, bins=[0, .2, .4, .6, .8, 1.0001])[0]] if len(x) else []
        lines.append(f"{col:16s} {len(x):6d} {x.mean():7.2f} {x.std():6.2f} {(x >= .5).mean():7.0%}   {list(hist)}")
    lines += ["", "Spearman correlation between measures:",
              tw[dcols + ["vote_spread"]].corr(method="spearman").round(2).to_string(),
              "",
              f"debate flips the single call's side on {((tw.c_single > .5) != (tw.c_debate > .5)).mean():.0%} of tweets",
              "",
              "How to read this:",
              "  - d_debate with a std near 0, or nearly all in one histogram bin  → the debate does not separate tweets (main risk).",
              "  - d_debate spread across bins                                      → usable; next step is the full run.",
              "  - vote_spread all 0 → the 3 samples are identical; raise temperature or the vote arm is meaningless.",
              "  - d_vote_mean is d of the averaged answer, so averaging alone pulls it toward 0.5; compare arms on vote_spread too.",
              "  - Read 10 rows of bull_case / bear_case in pilot_results.csv to check the arguments make sense."]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
