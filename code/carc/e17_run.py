"""E17: self-critique in ONE prompt, the instructor's question at the final presentation (2026-11-19).
Pre-specification: project/topic/2026-11-23-final-additions-prespec.md (§A).

Measurement only — nothing here touches prices. Two new arms, both on the samples E15 / E16 / the 11-18 extra run
already scored, so they line up with the debate and no-debate readings of the same 30 tweets:

  selfdebate   one call: the model lists the bullish evidence, the bearish evidence, checks both against the tweets,
               then answers SPLIT and LEAN (debate folded into one prompt, no separate agents)
  critique     one call: the model is shown its own earlier no-debate answers for the same tweets, critiques them
               against the tweets, then gives final SPLIT and LEAN (answer → self-critique → revise)

Days: E16's 200 Top Companies days (the 40 H2c days + 160 random), six independent 30-tweet samples each:
seeds 0, 2 (E16's pair: H2c raters read seed 0), seed 3 (E15 v2), seeds 4, 5, 6 (11-18 extra run).
Tweet order per sample = that sample's no-debate order (seeds 0, 2, 4, 6 oldest first; 3, 5 newest first), so the
critique arm sees the tweets in the order its first answers were given.
200 days × 6 samples × 2 arms = 2,400 calls. Seeds 0 and 2 run first (primary).

    python e17_run.py --build                         # Mac: write e17_days.jsonl
    python e17_run.py --host http://localhost:11434   # Windows: resumable; --minutes to stop early
    python e17_run.py --fake                          # Mac: pipeline test, writes made-up replies to a _FAKE folder
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import e13_day_run as e13
import e14_run as e14
import e15_run as e15
import e16_run as e16
import extra_1118_run as ex
from llm_ollama import Ollama

HERE = Path(__file__).resolve().parent
SEEDS_PRIMARY, SEEDS_SECONDARY = (0, 2), (3, 4, 5, 6)
# the two questions, word for word as in the frozen v1 prompts, without the "Reply with only …" format line
Q_SPLIT = e13.SPLIT.split(" Reply with only")[0]
Q_LEAN = e13.LEAN.split(" Reply with only")[0]
SELFDEBATE = ("{tweets}\n\nDo three things before you answer. First, in at most 60 words, state the strongest evidence "
              "in these tweets that the authors expect {ticker} to go up. Cite tweets by number and use only what they "
              "say; if few or none of the tweets support this side, say so plainly. Second, do the same for {ticker} "
              "going down. Third, in at most 40 words, check both against the tweets themselves. Then answer two "
              "questions, each with one integer from 0 to 100.\nsplit: {q_split}\nlean: {q_lean}\n"
              "Reply in JSON with the keys bull, bear, check, split, lean.")
CRITIQUE = ("{tweets}\n\nYou were asked two questions about these tweets, each answered with one integer from 0 to 100."
            "\nsplit: {q_split}\nlean: {q_lean}\nYour first answers were split = {s} and lean = {l}. In at most 80 "
            "words, critique these answers against the tweets themselves: are there tweets that support the other "
            "side, or tweets that take no side at all? Then give your final answers, each one integer from 0 to 100. "
            "Reply in JSON with the keys critique, split, lean.")
STR, INT = {"type": "string"}, {"type": "integer"}
SCHEMA_SD = {"type": "object", "properties": {"bull": STR, "bear": STR, "check": STR, "split": INT, "lean": INT},
             "required": ["bull", "bear", "check", "split", "lean"]}
SCHEMA_CR = {"type": "object", "properties": {"critique": STR, "split": INT, "lean": INT},
             "required": ["critique", "split", "lean"]}
TOK_SD, TOK_CR = 450, 260
E17_HASH = hashlib.sha256(json.dumps([e13.PROMPT_HASH, e14.E14_HASH, SELFDEBATE, CRITIQUE, SCHEMA_SD, SCHEMA_CR,
                                      TOK_SD, TOK_CR, SEEDS_PRIMARY, SEEDS_SECONDARY]).encode()).hexdigest()[:16]


def out_dir(fake=False):
    return HERE / "results" / f"2026-11-23-e17-{e13.MODEL.replace(':', '-')}{'_FAKE' if fake else ''}"


def jl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def first_int(text):
    m = re.search(r"\d{1,3}", text or "")
    return min(int(m.group()), 100) if m else None


def parse(reply):
    """(split, lean) as 0–1 from a JSON reply; falls back to the first integer after each key."""
    try:
        d = json.loads(reply)
        s, l = d.get("split"), d.get("lean")
    except (json.JSONDecodeError, TypeError, AttributeError):
        s = l = None
        for key in ("split", "lean"):
            m = re.search(rf'"{key}"\s*:\s*(\d{{1,3}})', reply or "")
            if m:
                s, l = (int(m.group(1)), l) if key == "split" else (s, int(m.group(1)))
    f = lambda v: min(int(v), 100) / 100 if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
    return f(s), f(l)


# ---------------- build (Mac) ----------------
def build():
    sel = {(r["ticker"], r["date"]): r for r in
           (dict(zip(("ticker", "date", "stratum"), l.split(",")[:3]))
            for l in (e16.out_dir() / "selected_days.csv").read_text().splitlines()[1:])}
    d15 = {r["uid"]: r for r in jl(e15.out_dir() / "e15_days.jsonl")}
    v1 = {r["uid"]: r for r in jl(e15.out_dir() / "v1.jsonl")}
    v2r = {r["uid"]: r for r in jl(e15.out_dir() / "v2.jsonl")}
    d16 = {r["uid"]: r for r in jl(e16.out_dir() / "e16_days.jsonl")}
    dx = {r["uid"]: r for r in jl(ex.out_dir() / "samples_days.jsonl")}
    sx = {r["uid"]: r for r in jl(ex.out_dir() / "samples.jsonl")}
    recs = []
    for (tk, d), s in sorted(sel.items()):
        for seed in SEEDS_PRIMARY + SEEDS_SECONDARY:
            if seed == 0:
                tw, order = d16[f"{tk}|{d}|s0"], "fwd"
                q = v1[f"{tk}|{d}|v1"]
                fs, fl = q["plain_split_fwd"], q["plain_lean_fwd"]
            elif seed in (2, 3):
                tw = d16[f"{tk}|{d}|s2"] if seed == 2 else d15[f"{tk}|{d}|s3"]
                order = d15[f"{tk}|{d}|s{seed}"]["plain_order"]
                q = v2r[f"{tk}|{d}|s{seed}"]
                fs, fl = q["plain_split"], q["plain_lean"]
            else:
                tw, q = dx[f"{tk}|{d}|s{seed}"], sx[f"{tk}|{d}|s{seed}"]
                order, fs, fl = tw["plain_order"], q["plain_split"], q["plain_lean"]
            if tw["tweets"] != d15.get(f"{tk}|{d}|{'v1' if seed == 0 else f's{seed}'}", tw)["tweets"]:
                sys.exit(f"tweet sample mismatch for {tk} {d} seed {seed}")
            fs_i, fl_i = first_int(fs), first_int(fl)
            if fs_i is None or fl_i is None:
                sys.exit(f"no first answer for {tk} {d} seed {seed}")
            recs.append({"uid": f"{tk}|{d}|s{seed}", "ticker": tk, "date": d, "seed": seed, "stratum": s["stratum"],
                         "n": tw["n"], "k": tw["k"], "order": order, "first_split": fs_i, "first_lean": fl_i,
                         "tweets": tw["tweets"]})
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "e17_days.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    orders = {s: sorted({r["order"] for r in recs if r["seed"] == s}) for s in SEEDS_PRIMARY + SEEDS_SECONDARY}
    print(f"wrote {path}: {len(recs)} samples on {len(sel)} days; orders {orders}; "
          f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; E17 hash {E17_HASH}")


# ---------------- scoring (Windows) ----------------
def prompts(r):
    tw = e13.tweets_block(r, r["order"])
    qs, ql = Q_SPLIT.format(ticker=r["ticker"]), Q_LEAN.format(ticker=r["ticker"])
    return (SELFDEBATE.format(tweets=tw, ticker=r["ticker"], q_split=qs, q_lean=ql),
            CRITIQUE.format(tweets=tw, q_split=qs, q_lean=ql, s=r["first_split"], l=r["first_lean"]))


def score(llm, r):
    rec, usage = {"uid": r["uid"], "e17_hash": E17_HASH}, {}
    p_sd, p_cr = prompts(r)
    for key, prompt, tok, schema in [("selfdebate", p_sd, TOK_SD, SCHEMA_SD), ("critique", p_cr, TOK_CR, SCHEMA_CR)]:
        text, p, c = llm.chat_usage(e13.msg(prompt), tok, fmt=schema)
        rec[key], usage[key] = text, [p, c]
    rec["usage"] = usage
    return rec


class FakeLLM:
    """Pipeline test only: made-up JSON replies, no model. Never mixed with real results (separate folder)."""
    def __init__(self):
        self.rng, self.usage = np.random.default_rng(0), {"calls": 0}

    def chat_usage(self, messages, max_tokens, fmt=None, **_):
        self.usage["calls"] += 1
        s, l = (int(x) for x in self.rng.integers(0, 101, 2))
        keys = fmt["required"]
        d = {k: ("none of the tweets support this" if self.rng.random() < .3 else "tweets [3] and [7] say so")
             for k in keys if k not in ("split", "lean")}
        d.update(split=s, lean=l)
        return json.dumps(d), len(messages[-1]["content"]) // 4, 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--fake", action="store_true", help="pipeline test with made-up replies (Mac, no model)")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--minutes", type=float, default=float("inf"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.build:
        return build()
    path = out_dir() / "e17_days.jsonl"
    if not path.exists():
        sys.exit(f"{path} missing: run --build on the Mac, then let OneDrive sync it")
    print(f"e17_days.jsonl sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}; E17 hash {E17_HASH}", flush=True)
    recs = jl(path)
    rng = np.random.default_rng(0)
    prim = [r for r in recs if r["seed"] in SEEDS_PRIMARY]
    sec = [r for r in recs if r["seed"] in SEEDS_SECONDARY]
    recs = [prim[i] for i in rng.permutation(len(prim))] + [sec[i] for i in rng.permutation(len(sec))]
    if args.fake:
        out = out_dir(fake=True)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "e17.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            llm = FakeLLM()
            for r in recs:
                f.write(json.dumps(score(llm, r)) + "\n")
        return print(f"fake replies for {len(recs)} samples → {out / 'e17.jsonl'}")
    llm = Ollama(args.host, e13.MODEL, num_ctx=e13.NUM_CTX, workers=args.workers)
    print("server models:", llm.ping(), flush=True)
    e14.run(llm, recs, score, out_dir() / "e17.jsonl", time.time() + args.minutes * 60, args.workers,
            "E17 self-critique arms")
    print(f"usage: {llm.usage}", flush=True)


if __name__ == "__main__":
    main()
