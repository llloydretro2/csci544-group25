# Data for the results slides (prepared 2026-11-17, before Mario's request list)

Built from the 2026-11-17 call:
- RQ1 as one paper-style table (arms × tweets / days / stability / cost / humans), with stability defined by an equation;
- like-for-like sample counts;
- RQ2 as an Antweiler & Frank-style regression table;
- each condition compared with a human rater.

To be extended once Mario's list arrives.

**Labels used below:**
- **[pre-registered]** = a confirmatory result, from the pre-specified analyses.
- **[exploratory]** = run on 2026-11-17 for these slides (`project/code/analysis/explore_1117.py` → `results/explore_1117.txt`); descriptive only.

---

## 1. RQ1 — one table for all arms

### Stability, as an equation

For a measure X and stock-day d, draw two independent random samples of that day's tweets, A and B (30 tweets each), and measure the day once from each:

```latex
\text{Stability}(X) \;=\; \rho_{\text{Spearman}}\!\left(\{X_d^{(A)}\}_{d=1}^{D},\; \{X_d^{(B)}\}_{d=1}^{D}\right)
```

1 = the days come out in the same order both times; 0 = the two readings are unrelated. For split-half versions (tweets split in two within each day), the full-length value uses Spearman–Brown: ρ_full = 2ρ / (1 + ρ).

### Table 1a — stock-day arms (the judge reads a whole day)

| Arm | What the judge sees | Data | Stock-days | Calls / tokens per reading | Stability | Closeness to a human rater [exploratory] |
|---|---|---|---:|---|---:|---:|
| Debate | tweets + bull case + bear case | Top Companies (E15) | 6,282 | 3 / 4,621 | **0.53** | 0.42 |
| No debate | tweets only | Top Companies (E15) | 6,282 | 1 / 1,382 | **0.70** | −0.13 |
| Bull case only | tweets + bull case | Top Companies (E16) | 200 | 2 / — | 0.53 | 0.24 |
| Bear case only | tweets + bear case | Top Companies (E16) | 200 | 2 / — | 0.55 | 0.26 |
| Cases only | both cases, no tweets | Top Companies (E16) | 200 | 3 / — | 0.58 | 0.06 |
| Human raters | the same 30 tweets | Top Companies (H2c) | 40 | — | — | **0.17** (human vs another human) |

Notes:
- **Stability column:**
  - E15 rows: 6,282 days, one sample per reading.
  - E16 rows: 200 days. On those 200 days the full debate scores 0.52 and no debate 0.79, so compare E16 rows with each other, not with the E15 rows.
- **Closeness column:** Spearman with each single rater over the 40 H2c days, averaged over the 3 raters (details in §3).
- **Cost:**
  - Tokens per call: bull case 1,493, bear case 1,477, judge 1,650, plain question 1,382.
  - E16 token counts were not logged per variant, so they are left blank.
  - Per stock-day, the full design runs both argument orders (6 calls with debate vs 4 without, including LEAN).
- Source: `results/cost_reliability.txt`, `results/e16_*.txt`, `results/explore_1117.txt`.

### Table 1b — tweet-level arms (each tweet scored, then one score per day)

E11, equinxx, 49,923 tweets on 856 stock-days (11,723 stance tweets).

| Arm | Calls per stance tweet | Human direction accuracy (E12, 100 tweets × 5 annotators) [pre-registered] | Split-half stability of the day's disagreement (AF) [exploratory] | … of the day's net bullishness (B) [exploratory] |
|---|---:|---:|---:|---:|
| Debate (bull, bear, judge × 2 orders) | 4 | 94% | 0.42 | 0.37 |
| Single call | 1 | 95% | 0.45 | 0.43 |
| 3 personas | 3 | — (not annotated) | 0.44 | 0.42 |
| FinBERT | — (not an LLM) | — | 0.37 | 0.49 |
| Annotators (reference) | — | 91–96% | — | — |

Notes:
- **Split-half:** each day's tweets are split at random into two halves; the halves are correlated across days, averaged over 50 splits, and stepped up to full length. Only days where both halves have a stance tweet are used (≈ 590 days).
- **Reading:** at tweet level all LLM arms are about equally stable; the debate is not more stable.
- **Human accuracy** is scored against the majority of the other annotators. On the 40 tweets where single call and debate differ: annotators 75–93%, single call 73%, debate 42%. Head to head on the 15 opposite-side tweets: single call 11, debate 4, p = 0.63 (too few to call).

---

## 2. Stability like-for-like (same number of samples vs same cost)

equinxx, the 100 E14 evaluation days (77 TSLA). One argument order per sample. Source: `results/cost_reliability.txt`.

| Samples per reading | Debate: calls / tokens | Debate stability | No debate: calls / tokens | No-debate stability |
|---:|---|---:|---|---:|
| 1 | 3 / 4,621 | 0.63 [0.48, 0.74] | 1 / 1,382 | 0.54 [0.35, 0.68] |
| 2 | 6 / 9,241 | 0.76 [0.65, 0.84] | 2 / 2,765 | 0.61 [0.44, 0.75] |
| 3 | 9 / 13,862 | 0.83 [0.76, 0.88] | 3 / 4,147 | 0.66 [0.49, 0.79] |

Two ways to line them up give opposite impressions, so the slide must show both:
- **Same number of samples (1 vs 1, 3 vs 3):** debate is more stable on equinxx (0.63 vs 0.54; 0.83 vs 0.66), but each debate reading costs 3.3× as much.
- **Same cost (3 calls each):** debate with 1 sample vs no debate with 3 samples: **0.63 vs 0.66, no difference**.
- **Top Companies** (6,282 days, 1 sample each): debate 0.53 vs no debate **0.70**. Here no debate is more stable even at 1 vs 1. No multi-sample retest exists on Top Companies.
- **E14's own evaluation** (results summary §9) paired samples slightly differently, with the first sample averaged over both argument orders: debate 0.58 / 0.74 / 0.83, no debate 0.63 / 0.66 / 0.68 for 1 / 2 / 3 samples. Pick one source and cite it; the table above (one order per sample) is the one used on the slides so far.

---

## 3. Each condition vs a human rater [exploratory]

H2c: 40 Top Companies stock-days, 3 raters, each reading the same 30 tweets the model read and rating "how divided are the authors" (0–100). Raters are anonymised; only aggregates are shown.

A human rater rated each day once, so a human "stability" (two different tweet samples) does not exist. The closest human reference is **how well one rater agrees with another rater**.

| Spearman with a single rater (mean of 3 raters) | All 40 days | Random 20 days |
|---|---:|---:|
| **Human vs another human** | **0.17** (pairs 0.35, 0.22, −0.05) | **0.08** (0.50, −0.10, −0.15) |
| Tweets + both cases (debate) | 0.42 | 0.32 |
| Tweets + bull case only | 0.24 | 0.20 |
| Tweets + bear case only | 0.26 | 0.21 |
| Tweets only (no debate) | −0.13 | 0.25 |
| Cases only, no tweets | 0.06 | 0.42 |

How to read this — important before it goes on a slide:
- **Raters barely agree with each other** (ICC 0.35, below the 0.50 pass line fixed in advance), so no condition can be judged against "the human". Every model condition agrees with a single rater at least as well as raters agree with each other.
- **The 40 days are not a random sample:** 20 of them were chosen because debate and no debate differ most (mostly strongly bearish TSLA days). On those days debate is closer to the raters, which is why debate leads on "all 40" (0.42 vs −0.13). On the 20 random days the ordering changes (no debate 0.25, debate 0.32, cases only 0.42) and is not stable.
- **Mario's question was whether debate pushes the measure away from humans.** These numbers do not show that. If anything, debate is closer to raters on the contested days. But the human benchmark is too unreliable to support any claim. The pre-registered rule says no verdict, and the slide should say so.

---

## 4. RQ2 — regression tables in the Antweiler & Frank layout

### Table 4a — E13, equinxx, 1,249 stock-days [pre-registered model; columns 1–3 and 6 descriptive]

Next-day log volatility; coefficient (t). Stock fixed effects in every model; standard errors clustered by day; SPLIT and LEAN z-scored.

| Feature | (1) market | (2) + sentiment | (3) + debate SPLIT, no sentiment | (4) + debate SPLIT + sentiment | (5) + no-debate SPLIT + sentiment | (6) both SPLITs + both sentiments |
|---|---|---|---|---|---|---|
| log σ today | +0.144 (3.32) | +0.133 (3.04) | +0.138 (3.22) | +0.131 (3.02) | +0.134 (3.01) | +0.132 (3.01) |
| log σ, 5-day mean | +0.270 (3.36) | +0.277 (3.49) | +0.270 (3.38) | +0.277 (3.48) | +0.276 (3.44) | +0.276 (3.47) |
| log σ, 22-day mean | +0.173 (2.13) | +0.171 (2.13) | +0.186 (2.29) | +0.179 (2.23) | +0.179 (2.16) | +0.178 (2.18) |
| log VIX | +0.399 (4.49) | +0.351 (3.92) | +0.383 (4.35) | +0.348 (3.91) | +0.355 (3.93) | +0.356 (3.96) |
| log(1 + tweets) | +0.033 (1.30) | +0.033 (1.29) | +0.026 (0.99) | +0.029 (1.10) | +0.033 (1.23) | +0.027 (1.02) |
| earnings today | −0.045 (−0.58) | −0.039 (−0.51) | −0.038 (−0.49) | −0.035 (−0.46) | −0.042 (−0.54) | −0.034 (−0.46) |
| earnings tomorrow | +0.412 (6.16) | +0.407 (6.09) | +0.397 (5.97) | +0.399 (5.95) | +0.407 (6.05) | +0.398 (5.95) |
| LEAN, debate (sentiment) | | −0.035 (−2.74) | | −0.031 (−2.25) | | −0.046 (−2.00) |
| **SPLIT, debate (abnormal)** | | | **+0.021 (1.97)** | **+0.012 (1.08)** | | +0.013 (1.08) |
| LEAN, no debate | | | | | −0.025 (−1.40) | +0.019 (0.74) |
| **SPLIT, no debate (abnormal)** | | | | | **+0.006 (0.39)** | −0.001 (−0.04) |
| n | 1,249 | 1,249 | 1,249 | 1,249 | 1,249 | 1,249 |
| R² (in sample) | 0.5945 | 0.5974 | 0.5959 | 0.5978 | 0.5962 | 0.5980 |

Reading:
- Sentiment (LEAN) matters (t −2.74; more bullish → calmer tomorrow).
- Debate SPLIT looks borderline significant without sentiment (t 1.97) but not with it (t 1.08, the pre-registered test).
- Adding any SPLIT moves R² by about 0.001.
- Column (4) and the 1.08 in column (6) match the official E13 results.

Source: `results/explore_1117_rq2_e13.csv`.

### Table 4b — every disagreement measure, one row each [pre-registered]

The coefficient of interest across all three experiments, in the stacked "one pipeline per row" style:

| Experiment | Data | Measure | t, no sentiment control | t, with sentiment control | Holm p (with control) | Out-of-sample |
|---|---|---|---:|---:|---:|---|
| E11 | equinxx, 856 days | debate (tweet-level AF) | 2.10 | 0.70 | 0.071 † | 70/30 test R² 0.485 vs baseline 0.489 |
| E11 | equinxx, 856 days | single call | 2.53 | 1.70 | 0.035 † | 0.480 |
| E11 | equinxx, 856 days | 3 personas | 2.62 | 1.72 | 0.035 † | 0.477 |
| E11 | equinxx, 856 days | FinBERT | −0.20 | −0.06 | 0.84 † | 0.489 |
| E13 | equinxx, 1,249 days | debate SPLIT | 1.97 | 1.08 | p 0.28 | rolling ΔMSE −0.00013 (no gain) |
| E15 | Top Companies, 6,285 days | debate SPLIT | 4.18 | 1.86 | 0.127 | R² 0.5483 → 0.5485 |
| E15 | Top Companies, 6,285 days | no-debate SPLIT | — | 1.85 | 0.130 | R² 0.5477 → 0.5478 |

† E11's Holm p-values are for the main test **without** the sentiment control (the control was a pre-specified robustness check). With the control, every arm is below 1.96.

The market-only baseline (equinxx, 70/30 split):

| Model | Test R² |
|---|---:|
| today's volatility + stock | 0.429 |
| + VIX + tweet count | 0.438 |
| + weekly and monthly volatility | 0.495 |

Upper bound on what a noise-free measure could add (E15): debate 0.88%, no debate 0.45%, shuffled-data reference 0.95%, VIX 1.16%.

**Not used:** an exploratory re-run of E11 in this layout (`explore_1117_rq2_e11.csv`) does **not** reproduce the official E11 t-values; the tweet-count control is built differently. Use the official E11 numbers above.

---

## 5. Things Mario may want and their status

| Request | Status |
|---|---|
| RQ1 table with arms, tweets, days, stability, cost, humans | §1 (Tables 1a, 1b) |
| Stability defined by an equation | §1 |
| 1-vs-1 and 3-vs-3 samples | §2: available on equinxx for debate and no debate only; Top Companies has 1 vs 1 only; single call and personas exist only at tweet level (split-half in Table 1b) |
| Stability for a human annotator | Not computable (each day rated once); human-vs-human agreement used instead (§3) |
| RQ2 table like Antweiler & Frank | §4 (Table 4a full; Table 4b one row per measure) |
| Two or three example observations | In the reply to Mario of 2026-11-15 (Q4) |
