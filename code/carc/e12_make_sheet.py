"""E12 (RQ1), step 1: build the 100-tweet labelling workbook for teammates.

Sampled from the 14B full run (results/2026-10-20-full-qwen2.5-14b-instruct-q4_K_M), so every arm has scores on
the same tweets. Three strata, because a simple random sample would almost never hit the cases that matter:

  differ  40 of the 191 stance tweets where the debate (both orders averaged) and the single call reach different
          calls: 118 on opposite sides + 73 where the debate lands exactly on 0.5 (undecided) while the single
          call picks a side — the only tweets where the debate could beat the single call
  agree   40 of the 5,195 stance tweets where they reach the same call
  nostance 20 of the 19,035 tweets the model judged to take no stance — checks the stance filter

Within each stratum the sample is spread across tickers. key.csv keeps the stratum and its population size, so
accuracy can be re-weighted to the whole run. Annotators see only ticker + tweet, in shuffled order.

    python e12_make_sheet.py
      → ../../annotation/2026-10-21-e12-100/E12_TEMPLATE.xlsx  (hand out)
      → ../../annotation/2026-10-21-e12-100/key.csv            (do not hand out)
"""
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import pilot_v2 as v2

HERE = Path(__file__).resolve().parent
RUN = HERE / "results" / "2026-10-20-full-qwen2.5-14b-instruct-q4_K_M"
OUT = HERE.parent.parent / "annotation" / "2026-10-21-e12-100"
OUT.mkdir(parents=True, exist_ok=True)
SIZES, SEED = {"differ": 40, "agree": 40, "nostance": 20}, 0

jl = lambda p: pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()])
t = pd.read_csv(RUN / "tweets.csv").merge(jl(RUN / "phase1.jsonl"), on="tid").merge(jl(RUN / "phase2.jsonl"), on="tid", how="left")
t["has_view"] = t.view.str.lower().str.startswith("yes")
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else float("nan")
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
side = lambda c: c.map(lambda x: "bullish" if x > .5 else "bearish" if x < .5 else "tie")
t["single_side"], t["debate_side"] = side(t.c_single), side(t.c_debate)
s = t[t.has_view]
t.loc[s.index, "stratum"] = (s.single_side != s.debate_side).map({True: "differ", False: "agree"})
t.loc[~t.has_view, "stratum"] = "nostance"

parts = []
for st, n in SIZES.items():
    pool = t[t.stratum == st]
    # spread across tickers: proportional allocation with at least 1 per ticker where available
    pick = pool.groupby("ticker", group_keys=False).apply(
        lambda g: g.sample(min(len(g), max(1, round(n * len(g) / len(pool)))), random_state=SEED))
    pick = pick.sample(min(n, len(pick)), random_state=SEED) if len(pick) > n else pick
    if len(pick) < n:
        pick = pd.concat([pick, pool.drop(pick.index).sample(n - len(pick), random_state=SEED)])
    pick = pick.assign(population=len(pool))
    parts.append(pick)
pick = pd.concat(parts).sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
pick["item"] = range(1, len(pick) + 1)
pick[["item", "tid", "ticker", "trading_day", "stratum", "population", "has_view", "c_single", "c_debate",
      "single_side", "debate_side"]].to_csv(OUT / "key.csv", index=False)

INSTRUCTIONS = [
    ("Labelling task — 100 tweets (Group 25, CSCI 544)", True),
    ("", False),
    ("For each tweet, decide what the AUTHOR thinks about the stock in the Ticker column — not the market in", False),
    ("general, and not other tickers the tweet mentions. Pick one label in column D:", False),
    ("", False),
    ("  bullish  — the author says or clearly implies this stock will go up (or is a good buy).", False),
    ("  bearish  — the author says or clearly implies this stock will go down (or is a sell / short).", False),
    ("  no view  — no stance on this stock: news without comment, a ticker in a list, trading advice,", False),
    ("             questions, jokes, or a stance only on another stock.", False),
    ("", False),
    ("Rules", True),
    ("  • Work alone. Don't look at anyone else's sheet or discuss items until everyone is done, and don't use ChatGPT or any other AI tool.", False),
    ("  • Go with your first reading, about 10–15 seconds per tweet (~25 minutes in total). If torn between two", False),
    ("    labels, pick the one you lean toward — disagreement between people is part of what we measure.", False),
    ("  • [URL] marks a removed link. You can't open it; judge the text only.", False),
    ("  • Column E is optional: a few words if a tweet was hard.", False),
    ("", False),
    ("When done: save as E12_<your initials>.xlsx and send it to Haosen.", True),
]
wb = Workbook()
ins = wb.active
ins.title = "Instructions"
for i, (line, bold) in enumerate(INSTRUCTIONS, start=1):
    ins.cell(row=i, column=1, value=line).font = Font(bold=bold, size=12 if bold else 11)
ins.column_dimensions["A"].width = 110
ws = wb.create_sheet("Label")
ws.append(["Item", "Ticker", "Tweet", "Label", "Note (optional)"])
for c in range(1, 6):
    ws.cell(row=1, column=c).font = Font(bold=True)
    ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="DCEFEC")
for r in pick.itertuples():
    ws.append([r.item, r.ticker, r.text, None, None])
for row in ws.iter_rows(min_row=2, max_row=len(pick) + 1):
    row[2].alignment = Alignment(wrap_text=True, vertical="top")
    for cell in (row[0], row[1], row[3], row[4]):
        cell.alignment = Alignment(vertical="top")
dv = DataValidation(type="list", formula1='"bullish,bearish,no view"', allow_blank=True,
                    showErrorMessage=True, errorTitle="Label", error="Pick bullish, bearish or no view.")
ws.add_data_validation(dv)
dv.add(f"D2:D{len(pick) + 1}")
for col, w in zip("ABCDE", [6, 8, 90, 12, 30]):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "C2"
wb.active = 0
wb.save(OUT / "E12_TEMPLATE.xlsx")
print(len(pick), pick.stratum.value_counts().to_dict(), pick.ticker.value_counts().to_dict(), "→", OUT)
