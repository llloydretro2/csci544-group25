"""Export the data behind the final-presentation tables for Mario (2026-11-18). Shares human labels (team decision).

    python export_for_mario.py   → project/presentations/final/group25-final-pres-for-mario/
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
OUT = PROJ / "presentations" / "final" / "group25-final-pres-for-mario"
RES = HERE / "results"
CARC = HERE.parent / "carc"
ANN = PROJ / "annotation"
sys.path.insert(0, str(CARC))
import pilot_v2 as v2  # noqa: E402
from e13_pilot_check import CONCEDE  # noqa: E402

MODEL = "qwen2.5-14b-instruct-q4_K_M"
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
for sub in ["human", "day_level", "tweet_level", "results"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# ---------- human: E12 ----------
E = ANN / "2026-10-21-e12-100"
key = pd.read_csv(E / "key.csv")
lab = {}
for f in sorted(E.glob("E12_*.xlsx")):
    if "TEMPLATE" in f.name:
        continue
    df = pd.read_excel(f, sheet_name="Label")
    lab[f"label_{f.stem.split('_', 1)[1]}"] = df.set_index("Item")["Label"].astype(str).str.strip().str.lower()
LAB = pd.DataFrame(lab)
cats = ["bullish", "bearish", "no view"]
cnt = pd.DataFrame({c: (LAB == c).sum(1) for c in cats})
LAB["human_majority"] = cnt.idxmax(1).where(cnt.max(1) >= 3, "no majority")
tw = pd.read_csv(CARC / "results" / f"2026-10-21-full-all-{MODEL}" / "tweets.csv")[["tid", "text"]]
e12 = key.merge(tw, on="tid", how="left").set_index("item").join(LAB)
e12.to_csv(OUT / "human" / "e12_100_tweets_labels_and_model.csv")

# ---------- human: H2c ----------
H2 = ANN / "2026-10-23-h2c-40"
hkey = pd.read_csv(H2 / "key.csv")
from openpyxl import load_workbook  # noqa: E402
rows = []
for f in sorted(H2.glob("H2C_*.xlsx")):
    if f.name == "H2C_TEMPLATE.xlsx":
        continue
    for row in load_workbook(f, data_only=True)["Rate"].iter_rows(values_only=True):
        if row[1] == "RATE":
            rows.append({"rater": f.stem[4:], "day_no": int(row[0]), "divided": row[3],
                         "lean": row[4] if len(row) > 4 else None, "share": row[5] if len(row) > 5 else None})
R = pd.DataFrame(rows)
W = R.pivot(index="day_no", columns="rater", values=["divided", "lean", "share"])
W.columns = [f"{a}_{b}" for a, b in W.columns]
h = hkey.set_index("day_no").join(W)
v1 = {r["uid"]: r for r in jl(CARC / "results" / f"2026-10-21-e15-{MODEL}" / "v1.jsonl")}
v2r = {r["uid"]: r for r in jl(CARC / "results" / f"2026-10-21-e15-{MODEL}" / "v2.jsonl")}
e16r = {r["uid"]: r for r in jl(CARC / "results" / f"2026-10-23-e16-{MODEL}" / "e16.jsonl")}
mods = []
for dn, r in h.iterrows():
    q, e = v1[f"{r.ticker}|{r.date}|v1"], e16r[f"{r.ticker}|{r.date}|s0"]
    mods.append({"day_no": dn,
                 "SPLIT_debate_bullfirst": pp(q["debate_split_bullfirst"]), "SPLIT_debate_bearfirst": pp(q["debate_split_bearfirst"]),
                 "SPLIT_nodebate_fwd": pp(q["plain_split_fwd"]), "SPLIT_nodebate_rev": pp(q["plain_split_rev"]),
                 "SPLIT_bullcase_only": pp(e["bullonly_split"]), "SPLIT_bearcase_only": pp(e["bearonly_split"]),
                 "SPLIT_cases_only_no_tweets": pp(e["argsonly_split"]),
                 "LEAN_debate_bullfirst": pp(q["debate_lean_bullfirst"]), "LEAN_nodebate_fwd": pp(q["plain_lean_fwd"]),
                 "bull_concedes": bool(CONCEDE.search(q["bull"] or "")), "bear_concedes": bool(CONCEDE.search(q["bear"] or "")),
                 "bull_case": q["bull"], "bear_case": q["bear"]})
h = h.join(pd.DataFrame(mods).set_index("day_no"))
h.to_csv(OUT / "human" / "h2c_40_days_ratings_and_model.csv")
days = {f"{d['ticker']}|{d['date']}": d for d in jl(CARC / "results" / f"2026-10-21-e15-{MODEL}" / "e15_days.jsonl")
        if d.get("part") in ("v1", "s0")}
trows = []
for dn, r in h.iterrows():
    d = days.get(f"{r.ticker}|{r.date}")
    for i, t in enumerate(d["tweets"] if d else []):
        trows.append({"day_no": dn, "ticker": r.ticker, "date": r.date, "tweet_no": i + 1, "text": t})
pd.DataFrame(trows).to_csv(OUT / "human" / "h2c_40_days_tweets_shown.csv", index=False)
for f in list(E.glob("*.xlsx")) + list(H2.glob("*.xlsx")):
    if "TEMPLATE" not in f.name:
        shutil.copy(f, OUT / "human" / f.name)
shutil.copy(E / "key.csv", OUT / "human" / "e12_key.csv")
shutil.copy(H2 / "key.csv", OUT / "human" / "h2c_key.csv")

# ---------- day level ----------
shutil.copy(RES / f"e13_{MODEL}_stockday.csv", OUT / "day_level" / "e13_equinxx_1249_stockdays_panel.csv")
e15 = []
for uid, q in v1.items():
    tk, dt, _ = uid.split("|")
    e15.append({"ticker": tk, "date": dt,
                "SPLIT_debate_bullfirst": pp(q["debate_split_bullfirst"]), "SPLIT_debate_bearfirst": pp(q["debate_split_bearfirst"]),
                "SPLIT_nodebate_fwd": pp(q["plain_split_fwd"]), "SPLIT_nodebate_rev": pp(q["plain_split_rev"]),
                "LEAN_debate_bullfirst": pp(q["debate_lean_bullfirst"]), "LEAN_debate_bearfirst": pp(q["debate_lean_bearfirst"]),
                "LEAN_nodebate_fwd": pp(q["plain_lean_fwd"]), "LEAN_nodebate_rev": pp(q["plain_lean_rev"]),
                "bull_concedes": bool(CONCEDE.search(q["bull"] or "")), "bear_concedes": bool(CONCEDE.search(q["bear"] or ""))})
E15 = pd.DataFrame(e15)
for s in ("s2", "s3"):                                   # independent re-samples (used for test–retest stability)
    E15[f"SPLIT_debate_{s}"] = [pp(v2r.get(f"{a}|{b}|{s}", {}).get("debate_split")) for a, b in zip(E15.ticker, E15.date)]
    E15[f"SPLIT_nodebate_{s}"] = [pp(v2r.get(f"{a}|{b}|{s}", {}).get("plain_split")) for a, b in zip(E15.ticker, E15.date)]
pr = pd.read_csv(PROJ / "data" / "processed_e15" / "prices.csv")
E15.to_csv(OUT / "day_level" / "e15_topcompanies_6285_days_model_scores.csv", index=False)
shutil.copy(PROJ / "data" / "processed_e15" / "prices.csv", OUT / "day_level" / "e15_topcompanies_prices.csv")
e16 = []
for uid, r in e16r.items():
    tk, dt, s = uid.split("|")
    e16.append({"ticker": tk, "date": dt, "sample": s, "SPLIT_bullcase_only": pp(r["bullonly_split"]),
                "SPLIT_bearcase_only": pp(r["bearonly_split"]), "SPLIT_cases_only_no_tweets": pp(r["argsonly_split"])})
pd.DataFrame(e16).to_csv(OUT / "day_level" / "e16_200_days_by_sample.csv", index=False)

# ---------- tweet level ----------
shutil.copy(RES / f"e11_{MODEL}_stockday.csv", OUT / "tweet_level" / "e11_equinxx_856_stockdays.csv")
RUN = CARC / "results" / f"2026-10-21-full-all-{MODEL}"
t = pd.read_csv(RUN / "tweets.csv").merge(pd.DataFrame(jl(RUN / "phase1.jsonl")), on="tid", how="left") \
      .merge(pd.DataFrame(jl(RUN / "phase2.jsonl")), on="tid", how="left").sort_values("tid").reset_index(drop=True)
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
for i in (1, 2, 3):
    t[f"c_persona{i}"] = t[f"persona{i}"].map(pp)
fb = pd.read_csv(RES / "finbert_scores.csv")
for c in ["p_positive", "p_negative", "p_neutral"]:
    t[f"finbert_{c}"] = fb[c].values
t[["tid", "ticker", "trading_day", "created_at", "has_view", "c_single", "c_debate", "c_persona1", "c_persona2",
   "c_persona3", "finbert_p_positive", "finbert_p_negative", "finbert_p_neutral", "text"]] \
    .to_csv(OUT / "tweet_level" / "e11_49923_tweets_scores.csv", index=False)

# ---------- results ----------
for f in ["vol_baseline.txt", "finbert_disagreement.txt", f"e11_{MODEL}.txt", f"e13_{MODEL}.txt", f"e14_{MODEL}.txt",
          f"e15_{MODEL}.txt", f"e16_{MODEL}.txt", "cost_reliability.txt", "upper_bound.txt", "rq1.txt",
          "explore_1117.txt", "explore_1118.txt", "explore_1117_rq2_e13.csv", "explore_1118_rq2_af_e13.csv",
          "explore_1118_rq2_af_e11.csv", "explore_1118_human_distance.csv"]:
    if (RES / f).exists():
        shutil.copy(RES / f, OUT / "results" / f)
print("done →", OUT)
for p in sorted(OUT.rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size / 1e6:8.2f} MB  {p.relative_to(OUT)}")
