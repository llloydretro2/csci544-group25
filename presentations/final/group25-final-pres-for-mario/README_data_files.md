# Data files behind the final-presentation tables (Group 25, 2026-11-18)

Read **`Group25_answers_and_tables_for_Mario.md`** first: Part A answers your questions, Part B has every table for your outline (sections 1, 4–9). This file lists the data those numbers come from.

Model: Qwen2.5-14B-Instruct, 4-bit, local. Model scores (SPLIT, LEAN, c) are on **0–1**. Human H2c ratings are on **0–100** (divide by 100 to compare).

## human/ — the annotation studies (shared with the team's agreement)

| File | What it holds |
|---|---|
| `e12_100_tweets_labels_and_model.csv` | **E12**, one row per tweet (100). Columns: ticker, day, sampling stratum (`differ` = single call and debate disagree, `agree`, `nostance`), tweet text, each annotator's label (bullish / bearish / no view), `human_majority` (≥ 3 of 5), model `has_view`, `c_single` and `c_debate` (P(bullish)), and the side each gives |
| `h2c_40_days_ratings_and_model.csv` | **H2c**, one row per stock-day (40). Columns: stratum (`h2c_differ` = days where debate and no debate differ most, `h2c_random`), each rater's Divided / Lean / Share (0–100), model SPLIT for every judge input (debate in both argument orders, no debate in both tweet orders, bull case only, bear case only, cases only), LEAN, whether the bull / bear agent conceded, and the two agents' full cases |
| `h2c_40_days_tweets_shown.csv` | the 30 tweets per day that both the raters and the model read |
| `E12_*.xlsx`, `H2C_*.xlsx`, `e12_key.csv`, `h2c_key.csv` | the original sheets and keys |

## day_level/ — the judge reads a whole stock-day

| File | What it holds |
|---|---|
| `e13_equinxx_1249_stockdays_panel.csv` | **E13** regression panel. `y` = next-day log Parkinson volatility; controls `lvol`, `lvol_w`, `lvol_m` (today, 5-day, 22-day), `lvix`, `ln_n` (log 1 + tweets), `earn_today`, `earn_next`; `y_volume`, `y_vol5` (secondary outcomes); `SPLIT_*`, `LEAN_*` z-scored; `*_abn` = minus the stock's own past average; `split` = 70/30 train / test |
| `e15_topcompanies_6285_days_model_scores.csv` | **E15** model scores per day: SPLIT and LEAN for debate (both orders) and no debate (both orders) on sample 0, concession flags, and SPLIT on two independent re-samples (`_s2`, `_s3`), which the test–retest stability uses |
| `e15_topcompanies_prices.csv` | daily prices for the five Top Companies stocks and the VIX |
| `e16_200_days_by_sample.csv` | **E16** ablation: SPLIT with bull case only / bear case only / cases only, two tweet samples per day |

## tweet_level/ — each tweet scored, then one score per day

| File | What it holds |
|---|---|
| `e11_49923_tweets_scores.csv` | **E11**, every kept equinxx tweet: `has_view` (takes a stance), `c_single`, `c_debate` (mean of both argument orders), `c_persona1–3`, FinBERT probabilities, text. A tweet's side is bullish if c > 0.5, bearish if c < 0.5 |
| `e11_equinxx_856_stockdays.csv` | the same aggregated per stock-day: bullish / bearish counts per arm (`nb_`, `ne_`), Antweiler–Frank index `AF_`, net bullishness `B_` |

## results/ — the original result logs

- `vol_baseline.txt`, `finbert_disagreement.txt`: market-only baseline and FinBERT.
- `e11_…txt`, `e13_…txt`, `e14_…txt`, `e15_…txt`, `e16_…txt`: each experiment's full output.
- `cost_reliability.txt`: tokens per call and the stability tables.
- `upper_bound.txt`: the noise-corrected bound.
- `rq1.txt`: E12 and H2c.
- `explore_1117*`, `explore_1118*`: the extra tables made for these slides (exploratory).
- `explore_1118b*`: the Nov 18 extra runs. Tweet-level arms vs the H2c raters (`_human_tweet_arms.csv`, `_h2c_days.csv`) and Top Companies 6-sample retest (`_tc_six_samples.csv`).
- `explore_1118c*`: does tweet overlap between retest samples inflate the equinxx stability? (`_overlap.csv`)
- `explore_1118d.txt`: position bias — the same input with the argument or tweet order swapped (Table 5.4).

Code that produced all of this: `project/code/carc/` (model runs, prompts in `e13_day_run.py` and `pilot_v2.py`) and `project/code/analysis/` (`*_analysis.py`, `explore_111*.py`, `export_for_mario.py`).
