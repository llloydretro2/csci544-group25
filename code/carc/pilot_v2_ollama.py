"""Pilot v2 (B5: model comparison) through an Ollama server — Haosen's RTX 4070 Ti on the LAN.

Same prompts, parsing and summary as pilot_v2.py, on the same 500 tweets (v2_sample.csv), so results
line up with the CARC (vLLM, bf16) and Mac (MLX, 4-bit) runs. One extra call per tweet: the judge again
with the two arguments in swapped order (validity test A found a ~0.07 first-position bias), stored as
`debate_swap` and summarised separately.

    python pilot_v2_ollama.py --host http://192.168.x.x:11434 --model qwen2.5:7b-instruct-q8_0 --n 10   # smoke test
    python pilot_v2_ollama.py --host http://192.168.x.x:11434 --model qwen2.5:7b-instruct-q8_0
    python pilot_v2_ollama.py --host http://192.168.x.x:11434 --model qwen2.5:14b-instruct-q4_K_M

Writes results/2026-10-19-v2-ollama-<model>/{raw.jsonl,results.csv,summary.txt}. Resumable: finished tweets
are appended to raw.jsonl and skipped on restart. Four tweets run at once (OLLAMA_NUM_PARALLEL=4).
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import pilot_v2 as v2
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
JUDGE_SWAPPED = ("Stock: {ticker}\nTweet: {text}\n\n"
                 "Argument that the author is BEARISH:\n{bear}\n\n"
                 "Argument that the author is BULLISH:\n{bull}\n\n"
                 "Weigh both arguments against the tweet itself. {question}")
KEYS = ["view", "single", "single7", "persona1", "persona2", "persona3", "bull", "bear", "debate", "debate7", "debate_swap"]


def score_tweet(llm, r):
    msg = lambda prompt, system=v2.SYSTEM: [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    ask = lambda q: v2.ASK.format(ticker=r.ticker, text=r.text, question=q.format(ticker=r.ticker))
    rec = {"row_id": int(r.row_id),
           "view": llm.chat(msg(ask(v2.VIEW))),
           "single": llm.chat(msg(ask(v2.NUMBER))),
           "single7": llm.chat(msg(ask(v2.RATING)))}
    for i, p in enumerate(v2.PERSONAS):
        rec[f"persona{i + 1}"] = llm.chat(msg(ask(v2.NUMBER), system=p))
    rec["bull"] = llm.chat(msg(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bullish")), max_tokens=160)
    rec["bear"] = llm.chat(msg(v2.ASK_CASE.format(ticker=r.ticker, text=r.text, side="bearish")), max_tokens=160)
    judge = lambda tpl, q: tpl.format(ticker=r.ticker, text=r.text, bull=rec["bull"], bear=rec["bear"],
                                      question=q.format(ticker=r.ticker))
    rec["debate"] = llm.chat(msg(judge(v2.JUDGE, v2.NUMBER)))
    rec["debate7"] = llm.chat(msg(judge(v2.JUDGE, v2.RATING)))
    rec["debate_swap"] = llm.chat(msg(judge(JUDGE_SWAPPED, v2.NUMBER)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=0, help="first n tweets only (smoke test); 0 = all 500")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = args.model.replace(":", "-").replace("/", "-")
    out = Path(args.out) if args.out else HERE / "results" / f"2026-10-19-v2-ollama-{tag}"
    if args.n:
        out = out.with_name(out.name + f"-smoke{args.n}")
    out.mkdir(parents=True, exist_ok=True)

    tw = pd.read_csv(HERE / "v2_sample.csv")
    if args.n:
        tw = tw.groupby("ticker", group_keys=False).head(-(-args.n // 6)).sort_values("row_id").head(args.n)
    llm = Ollama(args.host, args.model, workers=args.workers)
    print("server models:", llm.ping(), flush=True)

    raw_path = out / "raw.jsonl"
    done = {}
    if raw_path.exists():
        for line in raw_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["row_id"]] = rec
    todo = [r for r in tw.itertuples() if int(r.row_id) not in done]
    print(f"{len(tw)} tweets, {len(done)} done, {len(todo)} to go", flush=True)

    lock, t0 = threading.Lock(), time.time()
    with raw_path.open("a") as f, ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(score_tweet, llm, r) for r in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[rec["row_id"]] = rec
            if k % 20 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {len(done)}/{len(tw)}  {el / 60:.1f} min  ({el / k:.1f} s/tweet)", flush=True)
    t_gen = time.time() - t0

    raw = {k: [done[int(i)][k] for i in tw.row_id] for k in KEYS}
    res = v2.score(tw, raw)
    res["c_debate_swap"] = [v2.parse_prob(x) for x in raw["debate_swap"]]
    res["c_debate_avg"] = (res.c_debate + res.c_debate_swap) / 2
    res["d_debate_avg"] = res.c_debate_avg.map(v2.disagreement)
    res.to_csv(out / "results.csv", index=False)
    u = llm.usage
    header = [f"model {args.model} (Ollama, RTX 4070 Ti) | tweets {len(res)} | generation this session {t_gen / 60:.1f} min",
              f"calls this session {u['calls']} | prompt tokens {u['prompt']} | completion tokens {u['completion']} | "
              f"longest prompt {u['max_prompt']} tokens (num_ctx {llm.num_ctx})"]
    a, b = res.c_debate, res.c_debate_swap
    extra = ["", "Argument-order swap (judge 0–100):",
             f"  Spearman c original vs swapped  {a.corr(b, method='spearman'):.2f}",
             f"  side flips  {((a > .5) & (b < .5) | (a < .5) & (b > .5)).mean():.0%}",
             f"  mean c original / swapped  {a.mean():.3f} / {b.mean():.3f}"]
    text = v2.summarize(res, header) + "\n" + "\n".join(extra)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
