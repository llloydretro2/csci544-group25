"""E13 format pilot check (pre-specification §9 step 3). Looks at the model's replies only — never at volatility.

Checks: every 0–100 answer parses; arguments stay under the token cap and the 120-word limit; no switch into
Chinese; prompts fit the context (no silent truncation); how often a side says the tweets do not support it.

    python e13_pilot_check.py                 # reads results/2026-10-21-e13-day-<model>/pilot/<prompt hash>/results.jsonl
    python e13_pilot_check.py --full          # same checks on the full run's results.jsonl
→ prints, and writes pilot_check.txt next to the results
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import e13_day_run as e

CJK = re.compile(r"[㐀-鿿]")
# §7: an argument that concedes its side has little or no support in the tweets
CONCEDE = re.compile(r"\b(few|none|no (clear |real |direct |strong )?(support|evidence|indication)|"
                     r"do(es)? not (support|suggest|indicate|show)|not supported|insufficient)\b", re.I)


def parse(x):
    m = re.search(r"\b(\d{1,3})\b", x or "")
    return min(int(m.group(1)), 100) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=e.MODEL)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--run", default=None, help="override the run folder (tests)")
    args = ap.parse_args()
    out = Path(args.run) if args.run else e.run_dir(args.model)
    path = out / "results.jsonl" if args.full else out / "pilot" / e.PROMPT_HASH / "results.jsonl"
    days = {json.loads(l)["uid"]: json.loads(l) for l in (out / "days.jsonl").read_text(encoding="utf-8").splitlines()}
    R = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    L = [f"E13 {'FULL RUN' if args.full else 'FORMAT PILOT'} CHECK — {len(R)} stock-days, {path}",
         f"prompt hashes in file: {sorted({r['prompt_hash'] for r in R})}; current code: {e.PROMPT_HASH}", ""]

    L.append("== 0–100 answers: parse rate, and the spread of values (a constant answer would be useless)")
    worst = 1.0
    for f in e.NUMERIC:
        v = [parse(r[f]) for r in R]
        ok = [x for x in v if x is not None]
        worst = min(worst, len(ok) / len(v))
        odd = [r[f] for r, x in zip(R, v) if x is None or not re.fullmatch(r'\s*\{\s*"score"\s*:\s*\d{1,3}\s*\}\s*', r[f])][:3]
        L.append(f"  {f:22s} parsed {len(ok)}/{len(v)}  min {min(ok, default=-1):3d}  median "
                 f"{np.median(ok) if ok else -1:5.1f}  max {max(ok, default=-1):3d}  distinct {len(set(ok)):2d}"
                 + (f"   not exactly {{\"score\": N}}: {odd}" if odd else ""))
    L.append(f"  worst parse rate {worst:.1%} (target >= 98%)")
    L.append("")

    L.append("== arguments")
    for side in ("bull", "bear"):
        words = [len(r[side].split()) for r in R]
        capped = sum(r["usage"][side][1] >= e.ARG_TOKENS for r in R)
        concede = sum(bool(CONCEDE.search(r[side])) for r in R)
        L.append(f"  {side}: words median {np.median(words):.0f}, max {max(words)} (limit 120); "
                 f"hit the {e.ARG_TOKENS}-token cap {capped}; concede no support {concede}/{len(R)}")
    cjk = [(r["uid"], k) for r in R for k, v in r.items() if isinstance(v, str) and CJK.search(v)]
    L.append(f"  replies containing Chinese characters: {len(cjk)} {cjk[:5]}")
    L.append("")

    L.append("== context (num_ctx %d)" % e.NUM_CTX)
    est = [len(e.JUDGE.format(tweets=e.tweets_block(days[r["uid"]]), first=e.BULL_CASE.format(bull=r["bull"]),
                              second=e.BEAR_CASE.format(bear=r["bear"]), question=e.SPLIT)) / 3.0 for r in R]
    seen = [max(u[0] for u in r["usage"].values()) for r in R]
    L.append(f"  longest judge prompt, estimated at 3 chars/token: {max(est):.0f} tokens")
    L.append(f"  largest prompt_eval_count reported by Ollama: {max(seen)} (smaller than the prompt when the server "
             f"reuses a cached prefix; a value near {e.NUM_CTX} would mean truncation)")
    L.append("")

    L.append("== two example stock-days, full replies (for reading by eye)")
    for r in R[:2]:
        d = days[r["uid"]]
        L.append(f"--- {r['uid']}  ({d['k']} of {d['n']} tweets)")
        L += [f"  [{i + 1}] {t[:160]}" for i, t in enumerate(d["tweets"][:8])] + (["  ..."] if d["k"] > 8 else [])
        L.append(f"  BULL: {r['bull']}")
        L.append(f"  BEAR: {r['bear']}")
        L.append("  " + "  ".join(f"{f.replace('debate_', 'd_').replace('plain_', 'p_')}={r[f]!r}" for f in e.NUMERIC))
    txt = "\n".join(L)
    print(txt)
    (path.parent / "pilot_check.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
