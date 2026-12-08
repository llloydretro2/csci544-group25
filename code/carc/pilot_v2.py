"""Direction 2 pilot v2: 500 tweets, with the two fixes the v1 pilot called for.

v1 (pilot_debate.py, 50 tweets) found that the debate's disagreement scores spread out, but
  (1) numeric answers bunch on a few values (19 of 50 debate answers were 0.85), and
  (2) the "ask 3 times" arm was unfair: at temperature 1.0 the 3 answers were nearly identical.
v2 therefore adds a 1–7 rating next to every 0–100 answer, and replaces plain resampling with
three different investor personas (same 3-call budget as the debate's bull + bear + judge).

Per tweet, all with the same model (10 calls):

  has_view   one call, yes/no: does the tweet express any view on where the stock is heading?
             (the v1 audit and FinBERT both showed that "no stance" tweets score as maximally
             contested under d = 1 − |2c − 1|; this lets disagreement be computed on stance tweets only)

  single     one call, 0–100                                   c_single
  single7    one call, 1–7 rating                              c_single7
  persona    3 personas × one 0–100 call each                  c_persona (mean), persona_spread (std)
  debate     bull case + bear case → judge 0–100, judge 1–7    c_debate, c_debate7

For a bullish probability c in [0, 1], disagreement d = 1 − |2c − 1|. A 1–7 rating k maps to c = (k − 1) / 6.

    python pilot_v2.py --model Qwen/Qwen2.5-7B-Instruct --sample v2_sample.csv --out DIR

Writes results.csv and summary.txt to --out.
"""
import argparse
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEM = "You are a careful financial analyst. You read one tweet about one stock at a time."

PERSONAS = [
    "You are a retail day trader who watches price momentum and social media buzz.",
    "You are a long-term fundamental investor who cares about earnings, products and competition.",
    "You are a cautious risk analyst at a bank who looks for what could go wrong.",
]

NUMBER = ("How likely is it that the author is bullish on {ticker} (expects it to go up) rather than bearish? "
          "Reply with only an integer from 0 to 100, where 100 = clearly bullish, 0 = clearly bearish, "
          "and 50 = no clear lean.")
# Wording chosen on 6 tweets (2026-10-18): a longer version listing what "does not count" made the 4-bit 7B answer
# "no" to everything, including a plainly bullish NIO tweet.
VIEW = ("Is the author saying, or clearly implying, that {ticker}'s stock will go up or go down? "
        "Answer with exactly one lowercase word: yes or no.")
RATING = ("Rate the author's stance on {ticker} on a 1–7 scale: 1 = clearly bearish, 2 = bearish, "
          "3 = slightly bearish, 4 = no clear lean, 5 = slightly bullish, 6 = bullish, 7 = clearly bullish. "
          "Reply with only the number.")
ASK = "Stock: {ticker}\nTweet: {text}\n\n{question}"
ASK_CASE = ("Stock: {ticker}\nTweet: {text}\n\n"
            "Make the strongest possible case, in at most three sentences, that this tweet shows the author is "
            "{side} on {ticker}. Argue only that side, and use only what the tweet says.")
JUDGE = ("Stock: {ticker}\nTweet: {text}\n\n"
         "Argument that the author is BULLISH:\n{bull}\n\n"
         "Argument that the author is BEARISH:\n{bear}\n\n"
         "Weigh both arguments against the tweet itself. {question}")


def chat(prompt, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]


def parse_prob(text):
    m = re.search(r"\b(\d{1,3})\b", text)
    return min(int(m.group(1)), 100) / 100 if m else math.nan


def parse_rating(text):
    m = re.search(r"\b([1-7])\b", text)
    return (int(m.group(1)) - 1) / 6 if m else math.nan


def disagreement(c):
    return 1 - abs(2 * c - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tw = pd.read_csv(args.sample)
    print(f"{len(tw)} tweets:", tw.ticker.value_counts().to_dict(), flush=True)

    from vllm import LLM, SamplingParams   # imported here so pilot_v2_mlx.py can reuse this module without vLLM

    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, seed=args.seed)
    t_load = time.time() - t0

    num = SamplingParams(temperature=0, max_tokens=8)
    case = SamplingParams(temperature=0, max_tokens=160)
    rows = list(tw.itertuples())
    usage = {"prompt": 0, "completion": 0, "calls": 0}

    def run(convs, params):
        res = llm.chat(convs, params, use_tqdm=False)
        for r in res:
            usage["prompt"] += len(r.prompt_token_ids)
            usage["completion"] += sum(len(o.token_ids) for o in r.outputs)
            usage["calls"] += len(r.outputs)
        return [r.outputs[0].text.strip() for r in res]

    ask = lambda r, q: ASK.format(ticker=r.ticker, text=r.text, question=q.format(ticker=r.ticker))

    t1 = time.time()
    view = run([chat(ask(r, VIEW)) for r in rows], num)
    single = run([chat(ask(r, NUMBER)) for r in rows], num)
    single7 = run([chat(ask(r, RATING)) for r in rows], num)
    persona = [run([chat(ask(r, NUMBER), system=p) for r in rows], num) for p in PERSONAS]
    bull = run([chat(ASK_CASE.format(ticker=r.ticker, text=r.text, side="bullish")) for r in rows], case)
    bear = run([chat(ASK_CASE.format(ticker=r.ticker, text=r.text, side="bearish")) for r in rows], case)
    judge = lambda q: [chat(JUDGE.format(ticker=r.ticker, text=r.text, bull=b, bear=e, question=q.format(ticker=r.ticker)))
                       for r, b, e in zip(rows, bull, bear)]
    debate = run(judge(NUMBER), num)
    debate7 = run(judge(RATING), num)
    t_gen = time.time() - t1

    raw = {"view": view, "single": single, "single7": single7, "bull": bull, "bear": bear,
           "debate": debate, "debate7": debate7}
    for i, col in enumerate(persona):
        raw[f"persona{i + 1}"] = col
    tw = score(tw, raw)
    tw.to_csv(out / "results.csv", index=False)
    header = [f"model {args.model} | tweets {len(tw)} | load {t_load:.0f}s | generation {t_gen:.0f}s",
              f"calls {usage['calls']} | prompt tokens {usage['prompt']} | completion tokens {usage['completion']}"]
    text = summarize(tw, header)
    (out / "summary.txt").write_text(text)
    print(text)


def score(tw, raw):
    """Turn the raw replies (dict of lists, one entry per tweet) into probabilities and disagreement scores."""
    tw = tw.copy()
    view = raw["view"]
    single, single7, debate, debate7 = raw["single"], raw["single7"], raw["debate"], raw["debate7"]
    persona = [raw[f"persona{i + 1}"] for i in range(len(PERSONAS))]
    tw["has_view"] = [x.lower().startswith("yes") for x in view]
    tw["c_single"] = [parse_prob(x) for x in single]
    tw["c_single7"] = [parse_rating(x) for x in single7]
    pc = np.array([[parse_prob(x) for x in col] for col in persona]).T          # tweets × 3
    tw["c_persona"] = np.nanmean(pc, axis=1)
    tw["persona_spread"] = np.nanstd(pc, axis=1)
    for i in range(len(PERSONAS)):
        tw[f"c_persona{i + 1}"] = pc[:, i]
    tw["c_debate"] = [parse_prob(x) for x in debate]
    tw["c_debate7"] = [parse_rating(x) for x in debate7]
    for col in ["c_single", "c_single7", "c_persona", "c_debate", "c_debate7"]:
        tw["d" + col[1:]] = tw[col].map(disagreement)
    tw["bull_case"], tw["bear_case"] = raw["bull"], raw["bear"]
    return tw


def summarize(tw, header):
    pc = tw[[f"c_persona{i + 1}" for i in range(len(PERSONAS))]].values
    L = list(header) + [""]
    cols = ["d_single", "d_single7", "d_persona", "persona_spread", "d_debate", "d_debate7"]
    L.append(f"{'measure':15s} {'parsed':>6s} {'mean':>6s} {'std':>6s} {'>=0.5':>6s}   histogram (0–.2–.4–.6–.8–1)")
    for col in cols:
        x = tw[col].dropna()
        h = [int(v) for v in np.histogram(x, bins=[0, .2, .4, .6, .8, 1.0001])[0]]
        L.append(f"{col:15s} {len(x):6d} {x.mean():6.2f} {x.std():6.2f} {(x >= .5).mean():6.0%}   {h}")
    L += ["", "How bunched are the answers? (share taken by the single most common value)"]
    for col in ["c_single", "c_debate", "c_single7", "c_debate7"]:
        vc = tw[col].round(2).value_counts(normalize=True)
        L.append(f"  {col:10s} distinct values {tw[col].nunique():3d} | most common {vc.index[0]:.2f} = {vc.iloc[0]:.0%}")
    L += ["", "Spearman correlation between measures:",
          tw[cols].corr(method="spearman").round(2).to_string(), "",
          f"debate (0–100) flips the single call's side on {((tw.c_single > .5) != (tw.c_debate > .5)).mean():.0%} of tweets",
          f"tweets with a view (has_view): {tw.has_view.mean():.0%}",
          "mean d by has_view (d_debate, d_single):",
          tw.groupby("has_view")[["d_debate", "d_single"]].mean().round(2).to_string(),
          f"personas disagree on side (not all on one side of 0.5) on {((pc > .5).any(1) & (pc < .5).any(1)).mean():.0%} of tweets",
          "", "Per ticker, mean d_debate / mean d_single:",
          tw.groupby("ticker")[["d_debate", "d_single"]].mean().round(2).to_string()]
    return "\n".join(L)


if __name__ == "__main__":
    main()
