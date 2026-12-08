"""Pilot v2 on a Mac (Apple silicon, MLX), for a preview while the CARC jobs wait in the queue.

Same prompts, parsing and summary as pilot_v2.py (imported from it), but:
  - the model is a 4-bit MLX quantisation (default mlx-community/Qwen2.5-7B-Instruct-4bit),
    so numbers are a method preview, not directly comparable to the bf16 vLLM runs on CARC;
  - calls run one at a time, greedy, and each finished tweet is appended to raw.jsonl,
    so an interrupted run resumes where it stopped.

    python pilot_v2_mlx.py --n 200 --out results/2026-10-18-v2-mlx-7b-4bit
    python pilot_v2_mlx.py --n 3 --out /tmp/x          # speed check
The --n tweets are a ticker-stratified subset of v2_sample.csv (seed 0), so they also appear in the CARC run.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
from mlx_lm import generate, load

import pilot_v2 as v2

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen2.5-7B-Instruct-4bit")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = HERE / out
    out.mkdir(parents=True, exist_ok=True)

    tw = pd.read_csv(HERE / "v2_sample.csv")
    per = args.n // tw.ticker.nunique()
    sub = tw.groupby("ticker", group_keys=False).sample(n=per, random_state=0)
    sub = pd.concat([sub, tw.drop(sub.index).sample(args.n - len(sub), random_state=0)])
    sub = sub.sort_values("row_id").reset_index(drop=True)

    done = {}
    raw_path = out / "raw.jsonl"
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["row_id"]] = rec
    print(f"{len(sub)} tweets, {len(done)} already done", flush=True)

    t0 = time.time()
    model, tok = load(args.model)
    t_load = time.time() - t0

    usage = {"prompt": 0, "completion": 0, "calls": 0}

    def call(prompt, system=v2.SYSTEM, max_tokens=8):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        reply = generate(model, tok, prompt=text, max_tokens=max_tokens, verbose=False)
        usage["prompt"] += len(tok.encode(text))
        usage["completion"] += len(tok.encode(reply))
        usage["calls"] += 1
        return reply.strip()

    t1 = time.time()
    with raw_path.open("a") as f:
        for k, r in enumerate(sub.itertuples()):
            if r.row_id in done:
                continue
            ask = lambda q: v2.ASK.format(ticker=r.ticker, text=r.text, question=q.format(ticker=r.ticker))
            rec = {"row_id": int(r.row_id),
                   "view": call(ask(v2.VIEW)),
                   "single": call(ask(v2.NUMBER)),
                   "single7": call(ask(v2.RATING))}
            for i, p in enumerate(v2.PERSONAS):
                rec[f"persona{i + 1}"] = call(ask(v2.NUMBER), system=p)
            rec["bull"] = call(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bullish"), max_tokens=160)
            rec["bear"] = call(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bearish"), max_tokens=160)
            judge = lambda q: v2.JUDGE.format(ticker=r.ticker, text=r.text, bull=rec["bull"], bear=rec["bear"],
                                              question=q.format(ticker=r.ticker))
            rec["debate"] = call(judge(v2.NUMBER))
            rec["debate7"] = call(judge(v2.RATING))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[rec["row_id"]] = rec
            el = time.time() - t1
            print(f"  {len(done)}/{len(sub)}  {el / 60:.1f} min elapsed", flush=True)
    t_gen = time.time() - t1

    keys = ["view", "single", "single7", "persona1", "persona2", "persona3", "bull", "bear", "debate", "debate7"]
    raw = {k: [done[i][k] for i in sub.row_id] for k in keys}
    res = v2.score(sub, raw)
    res.to_csv(out / "results.csv", index=False)
    header = [f"model {args.model} (MLX, 4-bit, Mac) | tweets {len(res)} | load {t_load:.0f}s | "
              f"generation this session {t_gen / 60:.1f} min",
              f"calls this session {usage['calls']} | prompt tokens {usage['prompt']} | completion tokens {usage['completion']}"]
    text = v2.summarize(res, header)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
