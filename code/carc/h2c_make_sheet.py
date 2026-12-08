"""H2c: build the 40-day rating workbook for teammates (day-level disagreement, the human check for SPLIT).

Days: the 40 H2c days chosen by e16_run.py --build from E15's measures only (20 where E15 v2 debate and no-debate SPLIT
differ most, 20 random). Raters see the same 30 tweets the model saw in E15's seed-0 sample, oldest first, and answer
the same three questions the model answered (SPLIT, LEAN, STANCE), worded the same way. They never see model output.

    python h2c_make_sheet.py
      → ../../annotation/2026-10-23-h2c-40/H2C_TEMPLATE.xlsx   (hand out)
      → ../../annotation/2026-10-23-h2c-40/key.csv             (do not hand out)
"""
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import e15_run as e15
import e16_run as e16

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "annotation" / "2026-10-23-h2c-40"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0

sel = pd.read_csv(e16.out_dir() / "selected_days.csv")
sel = sel[sel.stratum.str.startswith("h2c")].sample(frac=1, random_state=SEED).reset_index(drop=True)
sel["day_no"] = range(1, len(sel) + 1)
days = {}
for l in (e15.out_dir() / "e15_days.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(l)
    if r["part"] == "v1":
        days[(r["ticker"], r["date"])] = r
sel["n"] = [days[(t, d)]["n"] for t, d in zip(sel.ticker, sel.date)]
sel[["day_no", "ticker", "date", "stratum", "gap", "n"]].to_csv(OUT / "key.csv", index=False)

INSTRUCTIONS = [
    ("Rating task — 40 stock-days (Group 25, CSCI 544)", True),
    ("", False),
    ("Each block on the 'Rate' sheet is one stock on one trading day: 30 tweets about that stock, posted between the", False),
    ("previous market close and that day's close, oldest first. Read the 30 tweets, then fill in the three numbers in", False),
    ("the yellow RATE row at the bottom of the block. Judge the AUTHORS of the tweets, not the stock itself.", False),
    ("", False),
    ("  Divided (0–100)  — How divided are the authors about where the stock is heading?", True),
    ("                     0 = they all lean the same way, or none of them takes a side;", False),
    ("                     100 = they are evenly split, with real support on both sides.", False),
    ("  Lean (0–100)     — On balance, do the authors lean bullish or bearish on this stock?", True),
    ("                     0 = clearly bearish, 50 = balanced or no lean, 100 = clearly bullish.", False),
    ("  Share (0–100)    — Roughly what percentage of the 30 tweets state or clearly imply a view on whether this", True),
    ("                     stock will go up or go down?", False),
    ("", False),
    ("Rules", True),
    ("  • Work alone. Don't discuss days with anyone, and don't use ChatGPT or any other AI tool.", False),
    ("  • Don't look up what the stock did that day or afterwards. Judge only the tweets.", False),
    ("  • Many tweets are bots, price alerts or lists of tickers. They take no side; don't count them as a view.", False),
    ("  • A tweet about another stock or the market in general takes no side on THIS stock unless it clearly does.", False),
    ("  • [URL] marks a removed link. Whole numbers only. About 4–5 minutes per day (~3 hours); two sittings is fine.", False),
    ("", False),
    ("When done: save as H2C_<your initials>.xlsx and send it to Haosen.", True),
]
wb = Workbook()
ins = wb.active
ins.title = "Instructions"
for i, (line, bold) in enumerate(INSTRUCTIONS, start=1):
    ins.cell(row=i, column=1, value=line).font = Font(bold=bold, size=12 if bold else 11)
ins.column_dimensions["A"].width = 120
ws = wb.create_sheet("Rate")
ws.append(["Day", "#", "Tweet", "Divided", "Lean", "Share"])
for c in range(1, 7):
    ws.cell(row=1, column=c).font = Font(bold=True)
    ws.cell(row=1, column=c).fill = PatternFill("solid", fgColor="DCEFEC")
head_fill, rate_fill = PatternFill("solid", fgColor="E8E8F4"), PatternFill("solid", fgColor="FFF4C2")
dv = DataValidation(type="whole", operator="between", formula1="0", formula2="100", allow_blank=True,
                    showErrorMessage=True, errorTitle="0–100", error="Enter a whole number from 0 to 100.")
ws.add_data_validation(dv)
for r in sel.itertuples():
    d = days[(r.ticker, r.date)]
    ws.append([r.day_no, "", f"DAY {r.day_no}:  ${r.ticker}  on {r.date}  ({d['k']} of {d['n']} tweets shown)"])
    for c in range(1, 7):
        ws.cell(row=ws.max_row, column=c).fill = head_fill
        ws.cell(row=ws.max_row, column=c).font = Font(bold=True)
    for i, tw in enumerate(d["tweets"], start=1):
        ws.append([r.day_no, i, tw])
        ws.cell(row=ws.max_row, column=3).alignment = Alignment(wrap_text=True, vertical="top")
    ws.append([r.day_no, "RATE", f"Your ratings for day {r.day_no} (${r.ticker}) →", None, None, None])
    for c in range(1, 7):
        ws.cell(row=ws.max_row, column=c).fill = rate_fill
    ws.cell(row=ws.max_row, column=3).font = Font(bold=True)
    dv.add(f"D{ws.max_row}:F{ws.max_row}")
    ws.append([])
for col, w in zip("ABCDEF", [6, 6, 100, 9, 9, 9]):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "C2"
wb.active = 0
wb.save(OUT / "H2C_TEMPLATE.xlsx")
print(len(sel), sel.stratum.value_counts().to_dict(), sel.ticker.value_counts().to_dict(), "→", OUT)
