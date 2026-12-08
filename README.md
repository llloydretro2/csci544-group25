# CSCI 544 Group 25: Does LLM-Debate-Measured Investor Disagreement Predict Stock Volatility?

Code, results, annotation sheets, reports and slides for our CSCI 544 (Fall 2026) project. This repository is a
read-only snapshot for the team; it is regenerated from Haosen's working copy, so please do not push to it
directly. Send changes or questions to Haosen.

**Where to start**

- `report/final/final-report-template.md`: every experiment with its data, setup, procedure, results and source
  file. Appendix A covers the experiments the main text does not use, Appendix B has the exact prompts.
- `topic/2026-11-10-results-summary-for-team.md`: the results summary sent to the team on Nov 10.
- `presentations/final/group25-final-pres-for-mario/Group25_answers_and_tables_for_Mario.md`: the tables behind
  the final presentation.

## Research questions

- **RQ1 (measurement).** Does a bull-bear debate followed by a judge measure day-level disagreement better than
  asking the model directly: more reproducibly across tweet samples, and closer to human judgment?
- **RQ2 (prediction).** Does LLM-measured disagreement predict next-day stock volatility beyond past volatility,
  market volatility (VIX) and sentiment?

## Setup in one paragraph

Model: Qwen2.5-14B-Instruct (4-bit, `qwen2.5:14b-instruct-q4_K_M`) served by Ollama on an RTX 4070 Ti,
temperature 0, seed 0, JSON-schema-constrained output. Day-level measures: **SPLIT** (how divided the day's
tweets are, 0-100) and **LEAN** (net direction), read from 30 tweets sampled per stock-day, with a debate (bull,
bear, judge) or by asking the judge directly. Forecasting model: HAR-style OLS of next-day log volatility with
ticker fixed effects, past volatility (1/5/22 days), log VIX, log(1 + tweets), earnings dummies, LEAN, |LEAN|
and abnormal SPLIT; day-clustered standard errors, Holm correction, rolling monthly out-of-sample test.

Data (both public, CC0, from Kaggle): **equinxx** "Stock Tweets for Sentiment Analysis and Prediction"
(2021-09-30 to 2022-09-29, primary) and **Top Companies** "Tweets about the Top Companies from 2015 to 2020"
(Metin et al. 2020, replication, 2015-01-05 to 2019-12-31). Prices from yfinance.

## Layout

```
code/
  clean_equinxx.py, clean_e15.py, profile_equinxx.py   data cleaning and profiling
  carc/        scripts that call the model (run on the Windows PC through Ollama) and their logs
    results/   summaries of the pilot and validity runs
  analysis/    analysis scripts (run on the Mac from the saved model outputs)
    results/   every result table as plain text (*.txt)
annotation/    human labelling workbooks (filled sheets per rater) and answer keys (key.csv)
report/        final/ report template; midterm/ LaTeX source and PDF; template/ ACL style
presentations/ midterm and final slides; final/ slide text and the data package for Mario
topic/         English progress reports sent to the team
```

## Experiments and where to find them

| Code | What | Model calls | Analysis | Result |
|---|---|---|---|---|
| P1-P4 | Pilots (7B and 14B, MLX / Ollama), stance filter | `carc/pilot_debate.py`, `pilot_v2*.py`, `make_v2_sample.py` | | `carc/results/2026-10-1*/summary.txt` |
| P5 | Validity checks A (argument swap), B (extreme groups), C (60 tweets vs humans) | `carc/validity_*.py` | same | `carc/results/2026-10-19-validity-*/` |
| V1 | First full run, tweet level (voided, see report A.5) | `carc/full_run.py` | `analysis/full_run_analysis.py`, `full_run_robustness.py`, `volume_and_absorption.py` | `analysis/results/full_*`, `volume_and_absorption.txt` |
| D1-D2 | Volatility baseline; FinBERT disagreement baseline | | `analysis/vol_baseline.py`, `finbert_score.py`, `finbert_disagreement.py` | `vol_baseline.txt`, `finbert_disagreement.txt` |
| E11 | Tweet level, equinxx: debate vs single call vs 3 personas vs FinBERT | `carc/prepare_full_all.py`, `full_run.py` | `analysis/e11_analysis.py` | `e11_*.txt` |
| E12 | 100 tweets labelled by 5 teammates | `carc/e12_make_sheet.py`, `e12_score.py` | `analysis/rq1_analysis.py` | `rq1.txt` |
| E13 | Day level, equinxx (prompt hash `68e6378239b605f1`), with power analysis | `carc/e13_day_run.py`, `e13_pilot_check.py` | `analysis/e13_power.py`, `e13_analysis.py` | `e13_*.txt` |
| E14 | Second version v2: 3 samples + STANCE (hash `172f1d919fb472bb`) | `carc/e14_run.py` | `analysis/e14_analysis.py` | `e14_*.txt` |
| E15 | Confirmatory replication on Top Companies (6,285 stock-days) | `carc/e15_run.py`, `code/clean_e15.py` | `analysis/e15_power.py`, `e15_analysis.py` (`--drop-ticker TSLA` for the no-TSLA run) | `e15_*.txt` |
| E16 | Ablation: which part of the debate carries the information | `carc/e16_run.py` | `analysis/e16_analysis.py` | `e16_*.txt` |
| H2c | 40 stock-days rated by 3 teammates | `carc/h2c_make_sheet.py` | `analysis/e16_analysis.py`, `rq1_analysis.py` | `rq1.txt` |
| M1 | Cost vs reliability | | `analysis/cost_reliability.py`, `estimate_tweet_tokens.py` | `cost_reliability.txt`, `tweet_tokens_estimate.txt` |
| M2 | Reliability-corrected upper bound | | `analysis/upper_bound.py` | `upper_bound*.txt` |
| X1-X2 | Split-half stability; tables in the style of Antweiler & Frank (2004) | | `analysis/explore_1117.py`, `explore_1118.py` | `explore_1117.txt`, `explore_1118.txt` |
| X3 | Extra runs for the final presentation | `carc/extra_1118_run.py` | `analysis/explore_1118b.py` | `explore_1118b.txt` |
| X4 | Tweet overlap between retest samples | | `analysis/explore_1118c.py` | `explore_1118c.txt` |
| X5 | Position bias (MT-Bench style) | | `analysis/explore_1118d.py` | `explore_1118d.txt` |
| E17 | Self-debate and self-critique in one prompt (hash `b30aefd76bc230f6`) | `carc/e17_run.py` | `analysis/e17_analysis.py` | `e17_*.txt` |
| B | What the debate changes vs asking directly | | `analysis/explore_1123.py` | `explore_1123.txt` |

Files ending in `_SHUFFLED` are the same analysis with the outcome shuffled across days, as a pipeline check:
any real effect should vanish there. `_FAKE` files come from a pipeline test with random model replies.

`analysis/panel.py` builds the stock-day panel and the volatility regression that every RQ2 analysis shares.

## What is not here

- The raw tweet data, price files and raw model outputs (`*.csv`, `*.jsonl`): too large, and regenerable from
  the public datasets and the scripts. Ask Haosen if you need a specific file.
- Haosen's working notes, including the pre-registration documents the script docstrings refer to
  (`topic/2026-10-2x-*-prespec.md`). Their content, including the decision rules and dates, is in the report
  template (sections 5.1 and 5.3, Appendix A and C).

## Running the code

Python 3.11+, with `pandas`, `numpy`, `scipy`, `openpyxl`, `yfinance`; FinBERT also needs `torch` and
`transformers`. The model-calling scripts in `carc/` need an Ollama server with the model pulled
(`ollama pull qwen2.5:14b-instruct-q4_K_M`) and take its address with `--host`. Each script's docstring gives
its exact command and output path.
