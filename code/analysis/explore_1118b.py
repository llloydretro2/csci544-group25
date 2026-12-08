"""Exploratory tables from the 2026-11-18 extra runs (code/carc/extra_1118_run.py). Run after the pre-registered tests.

  A. Items 2 + 3: tweet-level arms on the 40 H2c days (the 1,200 tweets the raters read). Each arm's daily
     Antweiler–Frank disagreement, defined exactly as in E11 (side = c > / < 0.5 on stance tweets; AF = sqrt(1 − B²)),
     compared with each human rater's "Divided" and the 3-rater mean; the day-level debate / no-debate SPLIT on the
     same days for reference. Arms: single call, 3 personas (mean c), tweet-level debate (mean of both orders),
     3 independent samples (mean c of 3 draws at T = 1), plus two spread measures (mean within-tweet SD).
  B. Item 4: Top Companies 3-vs-3 test–retest on E16's 200 days: mean SPLIT of samples {0, 2, 3} vs {4, 5, 6}
     (one order per sample; seed 0 uses its bull-first / oldest-first readings), debate and no debate.

    python explore_1118b.py   → results/explore_1118b.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CARC = HERE.parent / "carc"
ANN = HERE.parents[1] / "annotation"
sys.path.insert(0, str(CARC))
import e15_run as e15  # noqa: E402
import e16_run as e16  # noqa: E402
import pilot_v2 as v2  # noqa: E402

MODEL = "qwen2.5-14b-instruct-q4_K_M"
RUN = CARC / "results" / f"2026-11-18-extra-{MODEL}"
pp = lambda x: v2.parse_prob(x) if isinstance(x, str) else np.nan
jl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
rho = lambda a, b: spearmanr(a, b, nan_policy="omit")[0]
L = ["Exploratory: 2026-11-18 extra runs (after the pre-registered tests; descriptive only)", ""]

# ============================ A. tweet-level arms vs the H2c raters ============================
H2 = ANN / "2026-10-23-h2c-40"
hkey = pd.read_csv(H2 / "key.csv").set_index("day_no")
from openpyxl import load_workbook  # noqa: E402
rat = []
for f in sorted(H2.glob("H2C_*.xlsx")):
    if f.name == "H2C_TEMPLATE.xlsx":
        continue
    for row in load_workbook(f, data_only=True)["Rate"].iter_rows(values_only=True):
        if row[1] == "RATE":
            rat.append({"rater": f.stem[4:], "day_no": int(row[0]), "divided": row[3]})
R = pd.DataFrame(rat)
R["divided"] = pd.to_numeric(R.divided, errors="coerce") / 100
HW = R.pivot(index="day_no", columns="rater", values="divided").reindex(hkey.index)
HW.columns = [f"Rater {chr(65 + i)}" for i in range(HW.shape[1])]
RATERS = list(HW.columns)
HW["3-rater mean"] = HW[RATERS].mean(1)

t = pd.read_csv(RUN / "tweets.csv").merge(pd.DataFrame(jl(RUN / "phase1.jsonl")), on="tid") \
      .merge(pd.DataFrame(jl(RUN / "phase2.jsonl")), on="tid", how="left")
t["has_view"] = t.view.fillna("").str.lower().str.startswith("yes")
t["c_single"] = t.single.map(pp)
t["c_debate"] = (t.debate.map(pp) + t.debate_swap.map(pp)) / 2
P_ = t[["persona1", "persona2", "persona3"]].apply(lambda c: c.map(pp))
V_ = t[["vote1", "vote2", "vote3"]].apply(lambda c: c.map(pp))
t["c_persona"], t["sd_persona"] = P_.mean(1), P_.std(1, ddof=0)
t["c_vote"], t["sd_vote"] = V_.mean(1), V_.std(1, ddof=0)
v = t[t.has_view]
ARMS = {"single call": "c_single", "3 personas": "c_persona", "debate (tweet level)": "c_debate",
        "3 independent samples": "c_vote"}


def af(c):
    c = c.dropna()
    nb, ne = (c > .5).sum(), (c < .5).sum()
    return np.sqrt(1 - ((nb - ne) / (nb + ne)) ** 2) if nb + ne else np.nan


day = pd.DataFrame(index=hkey.index)
day["n_stance"] = v.groupby("day_no").size().reindex(hkey.index).fillna(0).astype(int)
for name, col in ARMS.items():
    g = v.groupby("day_no")[col]
    day[f"AF {name}"] = g.apply(af).reindex(hkey.index)
    day[f"nb {name}"] = g.apply(lambda c: (c > .5).sum()).reindex(hkey.index).fillna(0)
    day[f"ne {name}"] = g.apply(lambda c: (c < .5).sum()).reindex(hkey.index).fillna(0)
day["spread 3 personas"] = v.groupby("day_no").sd_persona.mean().reindex(hkey.index)
day["spread 3 independent samples"] = v.groupby("day_no").sd_vote.mean().reindex(hkey.index)
v1 = {r["uid"]: r for r in jl(e15.out_dir() / "v1.jsonl")}
day["SPLIT debate (day level)"] = [pp(v1[f"{r.ticker}|{r.date}|v1"]["debate_split_bullfirst"]) for r in hkey.itertuples()]
day["SPLIT no debate (day level)"] = [pp(v1[f"{r.ticker}|{r.date}|v1"]["plain_split_fwd"]) for r in hkey.itertuples()]
day = day.join(hkey[["ticker", "date", "stratum"]]).join(HW)

L.append("== A. Tweet-level arms on the 40 H2c days (1,200 tweets the raters read; same model, prompts, decoding as E11)")
L.append(f"   stance tweets: {int(day.n_stance.sum())} of {len(t)} ({t.has_view.mean():.0%}); per day: median "
         f"{day.n_stance.median():.0f}, range {day.n_stance.min()}–{day.n_stance.max()}; days with 0 stance tweets "
         f"{(day.n_stance == 0).sum()}, with ≥ 5: {(day.n_stance >= 5).sum()}")
L.append(f"   (E11 on equinxx: 23% of tweets take a stance.) AF is undefined on a day with no counted side.")
bull_share = {n: (v[c] > .5).sum() / ((v[c] > .5).sum() + (v[c] < .5).sum()) for n, c in ARMS.items()}
L.append("   share of counted stance tweets called bullish: " + "; ".join(f"{n} {s:.0%}" for n, s in bull_share.items()))
sides = {n: np.sign(v[c] - .5) for n, c in ARMS.items()}
L.append("   same side as the single call, per stance tweet: " +
         "; ".join(f"{n} {(sides[n] == sides['single call']).mean():.0%}" for n in ARMS if n != "single call") +
         "  → where they agree on every tweet, their daily AF is identical")
L.append("   days with AF > 0 (at least one bullish AND one bearish tweet): " +
         "; ".join(f"{n} {(day[f'AF {n}'] > 0).sum()}" for n in ARMS))
L.append("")
MEAS = [f"AF {n}" for n in ARMS] + ["spread 3 personas", "spread 3 independent samples",
                                     "SPLIT debate (day level)", "SPLIT no debate (day level)"]
rows = []
for scope, idx in [("all 40 days", day.index), ("20 contested days", day.index[day.stratum == "h2c_differ"]),
                   ("20 random days", day.index[day.stratum == "h2c_random"])]:
    L.append(f"   -- {scope}  (MAE = mean |measure − human| on 0–1, lower is closer; ρ = Spearman vs the 3-rater mean;"
             f" n = days where the measure is defined)")
    L.append("   " + f"{'measure':34s}{'n':>4s}" + "".join(f"{h + ' MAE':>15s}" for h in RATERS + ["3-rater mean"])
             + f"{'ρ vs mean':>11s}{'mean':>8s}")
    for m in MEAS:
        d = day.loc[idx]
        d = d[d[m].notna()]
        maes = [float((d[m] - d[h]).abs().mean()) for h in RATERS + ["3-rater mean"]]
        r = rho(d[m], d["3-rater mean"]) if len(d) > 2 else np.nan
        L.append("   " + f"{m:34s}{len(d):4d}" + "".join(f"{x:15.3f}" for x in maes) + f"{r:11.2f}{d[m].mean():8.3f}")
        rows.append({"scope": scope, "measure": m, "n days": len(d), **{f"MAE vs {h}": x for h, x in
                     zip(RATERS + ["3-rater mean"], maes)}, "Spearman vs 3-rater mean": r, "mean": d[m].mean()})
    hh = [float((day.loc[idx, a] - day.loc[idx, b]).abs().mean()) for i, a in enumerate(RATERS) for b in RATERS[i + 1:]]
    hr = [rho(day.loc[idx, a], day.loc[idx, b]) for i, a in enumerate(RATERS) for b in RATERS[i + 1:]]
    L.append(f"   {'human vs another human':34s} MAE {', '.join(f'{x:.3f}' for x in hh)}; ρ {', '.join(f'{x:.2f}' for x in hr)}")
    L.append("")
same = day[day[[f"AF {n}" for n in ARMS]].notna().all(1)].index
L.append(f"   same-days check ({len(same)} days where every tweet-level AF is defined): ρ vs 3-rater mean — " +
         "; ".join(f"{m.replace('AF ', '')} {rho(day.loc[same, m], day.loc[same, '3-rater mean']):.2f}" for m in MEAS))
L.append("")
pd.DataFrame(rows).to_csv(OUT / "explore_1118b_human_tweet_arms.csv", index=False)
day.drop(columns=RATERS).to_csv(OUT / "explore_1118b_h2c_days.csv")
u2 = len(v)
L.append(f"   calls: phase 1 {2 * len(t):,} (stance + single, every tweet); phase 2 {10 * u2:,} "
         f"(3 personas + 4 debate + 3 samples, {u2} stance tweets)")
L.append("")

# ============================ B. Top Companies 3 vs 3 ============================
v2r = {r["uid"]: r for r in jl(e15.out_dir() / "v2.jsonl")}
new = {r["uid"]: r for r in jl(RUN / "samples.jsonl")}
sel = pd.read_csv(e16.out_dir() / "selected_days.csv")
S = {}
for arm, k0, kv in [("debate", "debate_split_bullfirst", "debate_split"), ("no debate", "plain_split_fwd", "plain_split")]:
    M = pd.DataFrame(index=pd.MultiIndex.from_frame(sel[["ticker", "date"]]))
    M["s0"] = [pp(v1[f"{a}|{b}|v1"][k0]) for a, b in M.index]
    for s in (2, 3):
        M[f"s{s}"] = [pp(v2r[f"{a}|{b}|s{s}"][kv]) for a, b in M.index]
    for s in (4, 5, 6):
        M[f"s{s}"] = [pp(new[f"{a}|{b}|s{s}"][kv]) for a, b in M.index]
    S[arm] = M
A_, B_ = ["s0", "s2", "s3"], ["s4", "s5", "s6"]
sb = lambda r, m: m * r / (1 + (m - 1) * r)
L.append(f"== B. Top Companies test–retest, {len(sel)} E16 days (all > 30 tweets; 6 independent 30-tweet samples per day)")
L.append("   one argument / tweet order per sample (seeds 0, 2, 4, 6 bull first / oldest first; 3, 5 bear first / newest first)")
L.append(f"   {'':12s}{'1 vs 1 (mean of 9 cross pairs)':>32s}{'3 vs 3':>9s}{'95% CI (days bootstrap)':>26s}"
         f"{'Spearman–Brown 3 from 1':>26s}{'parse fails':>13s}")
rng = np.random.default_rng(0)
boot = {}
for arm, M in S.items():
    one = np.mean([rho(M[a], M[b]) for a in A_ for b in B_])
    ma, mb = M[A_].mean(1), M[B_].mean(1)
    three = rho(ma, mb)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(M), len(M))
        bs.append(rho(ma.iloc[i].values, mb.iloc[i].values))
    boot[arm] = np.array(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    L.append(f"   {arm:12s}{one:32.2f}{three:9.2f}{f'[{lo:.2f}, {hi:.2f}]':>26s}{sb(one, 3):26.2f}"
             f"{int(M.isna().sum().sum()):13d}")
rng = np.random.default_rng(1)
diff = []
Md, Mp = S["debate"], S["no debate"]
for _ in range(2000):
    i = rng.integers(0, len(Md), len(Md))
    diff.append(rho(Md[A_].mean(1).iloc[i].values, Md[B_].mean(1).iloc[i].values)
                - rho(Mp[A_].mean(1).iloc[i].values, Mp[B_].mean(1).iloc[i].values))
lo, hi = np.percentile(diff, [2.5, 97.5])
L.append(f"   debate − no debate, 3 vs 3: {np.mean(diff):+.2f} [95% CI {lo:+.2f}, {hi:+.2f}] (paired bootstrap over days)")
# cost per sample, from the new samples' logged usage
us = pd.DataFrame([{k: sum(v) for k, v in r["usage"].items()} for r in new.values()])
deb = (us.bull + us.bear + us.debate_split).mean()
pl = us.plain_split.mean()
L.append(f"   tokens per SPLIT reading (logged, same definition as cost_reliability.txt): debate {deb:,.0f} (3 calls), "
         f"no debate {pl:,.0f} (1 call), {deb / pl:.1f}×")
L.append(f"   equal cost: debate 1 vs 1 = {np.mean([rho(Md[a], Md[b]) for a in A_ for b in B_]):.2f} "
         f"(~{deb:,.0f} tokens per reading) vs no debate 3 vs 3 = {rho(Mp[A_].mean(1), Mp[B_].mean(1)):.2f} "
         f"(~{3 * pl:,.0f} tokens)")
L.append("   For reference (results/cost_reliability.txt): equinxx 3 vs 3 debate 0.83 / no debate 0.66; "
         "Top Companies 1 vs 1 (all 6,282 days) debate 0.53 / no debate 0.70.")
pd.concat({k: m for k, m in S.items()}, axis=1).to_csv(OUT / "explore_1118b_tc_six_samples.csv")

(OUT / "explore_1118b.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
