"""Position bias, MT-Bench style (exploratory, 2026-11-18): does swapping the argument / tweet order change the answer?

  E11  tweet-level debate: judge with the bull case first vs the bear case first (11,723 stance tweets, equinxx)
  E13  day level, equinxx, 1,249 stock-days: debate bull-first vs bear-first; no debate oldest-first vs newest-first
  E15  day level, Top Companies, 6,285 stock-days: same

    python explore_1118d.py   → results/explore_1118d.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "carc"))
import e13_day_run as e13  # noqa: E402
import e15_run as e15  # noqa: E402
import pilot_v2 as v2  # noqa: E402

pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
L = ["Position bias: same input, order swapped (exploratory)", ""]

p2 = pd.DataFrame(jl(HERE.parent / "carc" / "results" / f"2026-10-21-full-all-{e13.MODEL.replace(':', '-')}" / "phase2.jsonl"))
a, b = p2.debate.map(pp), p2.debate_swap.map(pp)
sa, sb = np.sign(a - .5), np.sign(b - .5)
ok = (sa != 0) & (sb != 0)
L.append(f"E11 tweet-level debate ({len(p2):,} stance tweets): same side in both orders {(sa[ok] == sb[ok]).mean():.1%}; "
         f"mean P(bullish) bull first {a.mean():.3f}, bear first {b.mean():.3f}; mean |difference| {np.nanmean((a - b).abs()):.3f}")
L.append("")
d13 = {r["uid"]: r for r in jl(e13.run_dir(e13.MODEL) / "days.jsonl")}
sets = {"E13 equinxx": [r for r in jl(e13.run_dir(e13.MODEL) / "results.jsonl") if d13[r["uid"]]["set"] == "main"],
        "E15 Top Companies": jl(e15.out_dir() / "v1.jsonl")}
L.append(f"{'day level':20s}{'measure':34s}{'n':>7s}{'Spearman':>10s}{'mean A':>8s}{'mean B':>8s}{'B − A':>8s}{'mean |A − B|':>14s}")
for name, recs in sets.items():
    for k1, k2, lab in [("debate_split_bullfirst", "debate_split_bearfirst", "debate SPLIT (A bull first, B bear first)"),
                        ("plain_split_fwd", "plain_split_rev", "no-debate SPLIT (A oldest, B newest first)"),
                        ("debate_lean_bullfirst", "debate_lean_bearfirst", "debate LEAN"),
                        ("plain_lean_fwd", "plain_lean_rev", "no-debate LEAN")]:
        x = np.array([pp(r[k1]) for r in recs])
        y = np.array([pp(r[k2]) for r in recs])
        L.append(f"{name:20s}{lab:34s}{len(x):7d}{spearmanr(x, y, nan_policy='omit')[0]:10.2f}{np.nanmean(x):8.3f}"
                 f"{np.nanmean(y):8.3f}{np.nanmean(y - x):+8.3f}{np.nanmean(abs(x - y)):14.3f}")
(HERE / "results" / "explore_1118d.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
