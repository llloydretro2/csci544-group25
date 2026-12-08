"""Validity test C, step 1: build the 60-tweet annotation workbook for the group.

60 of the 200 tweets in the Mac v2 run (10 per ticker, seed 0), shuffled. Annotators see only the
ticker and the tweet — no model scores — and pick one label per tweet: bullish / bearish / no view.
Everyone fills their own copy, without looking at anyone else's, so per-tweet human disagreement
is independent. validity_c_score.py then compares that disagreement with the model's.

    python validity_c_make_sheet.py
        → ../../annotation/2026-10-19-mini60/mini60_TEMPLATE.xlsx   (hand this out)
        → ../../annotation/2026-10-19-mini60/key.csv               (item → row_id; do not hand out)
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
SRC = HERE / "results" / "2026-10-18-v2-mlx-7b-4bit" / "results.csv"
OUT = HERE.parent.parent / "annotation" / "2026-10-19-mini60"
OUT.mkdir(parents=True, exist_ok=True)

tw = pd.read_csv(SRC)
pick = tw.groupby("ticker", group_keys=False).sample(n=10, random_state=0).sample(frac=1, random_state=1)
pick = pick.reset_index(drop=True)
pick["item"] = range(1, len(pick) + 1)
pick[["item", "row_id", "ticker"]].to_csv(OUT / "key.csv", index=False)

INSTRUCTIONS = [
    ("Mini annotation — 60 tweets (Group 25, CSCI 544)", True),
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
    ("  • Work alone. Do not look at anyone else's sheet and do not discuss items until everyone is done.", False),
    ("  • Go with your first reading; about 10–15 seconds per tweet. If torn between two labels, pick the", False),
    ("    one you lean toward — the disagreement between people is exactly what we are measuring.", False),
    ("  • [URL] marks a removed link. You cannot open it; judge the text only.", False),
    ("  • Column E is optional: a few words if a tweet was hard.", False),
    ("", False),
    ("When done: save as mini60_<your initials>.xlsx and send it to Haosen.", True),
]

wb = Workbook()
ins = wb.active
ins.title = "Instructions"
for i, (line, bold) in enumerate(INSTRUCTIONS, start=1):
    ins.cell(row=i, column=1, value=line).font = Font(bold=bold, size=12 if bold else 11)
ins.column_dimensions["A"].width = 110

ws = wb.create_sheet("Label")
head = ["Item", "Ticker", "Tweet", "Label", "Note (optional)"]
ws.append(head)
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
wb.save(OUT / "mini60_TEMPLATE.xlsx")
print(len(pick), "items", pick.ticker.value_counts().to_dict(), "→", OUT)
