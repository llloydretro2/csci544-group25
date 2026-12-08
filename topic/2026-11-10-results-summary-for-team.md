# Group 25 — Complete Results Summary (as of Nov 10)

*From Haosen. All experiments are now finished, including the human labels. This document records **every** experiment we ran, in order: what we did, what came out, and how to read it. §16 lists the two deliverables still ahead.*

*It is background, not report text: when you write a section of the final report, please write it in your own words (course AI policy). Every number comes from the files listed in §16, so any of them can be checked.*

**Thank you** to everyone who labelled: Kevin, Mike, Mario, Nikita and Will (E12, 100 tweets each), and Mike and Mario (H2c, 40 stock-days each, about 3 hours). Haosen was the third H2c rater.

---

## Contents

1. Summary
2. Grades so far
3. The project and its two research questions
4. Data
5. Phase 1 (E1–E10): baseline, FinBERT, pilots, validity checks
6. First full run and first main test (voided) — and why
7. E11: disagreement between tweets
8. E13: stock-day debate
9. E14: a second, more stable version of the measure
10. E15: confirmation on a new, independent dataset
11. Measurement cost, reliability and error analysis
12. E16: which part of the debate does the work?
13. Upper bound: could a perfect measurement help?
14. RQ1: human labels (E12, H2c)
15. Overall conclusions and lessons
16. Next steps: final presentation and final report
17. Where to find things

---

## 1. Summary

1. **Prediction (RQ2): no predictive value.** On two independent datasets and in every pre-registered test, AI-measured disagreement on Twitter does not predict next-day volatility once past volatility and the day's overall sentiment are known. Correcting for measurement noise, its contribution is at most 0.9% of explained variance (one-sided 95% bound), less than the VIX alone adds, and no larger than the bound we get on shuffled data.
2. **Measurement (RQ1): debate is not a better measuring tool.** It costs 3.3× the tokens of a direct question. It was more stable on the first dataset only when given three times the budget, and less stable on the second dataset. Giving the judge only one side's argument works as well as the full debate. Human labels cannot tell debate and a single call apart, either for single tweets or for whole days.
3. **The concept itself is hard to measure.** Three human raters could not agree on how "divided" a stock-day's tweets are (ICC 0.35). Part of the measurement problem lies in the concept, not only in the model.
4. **The apparent signal is sentiment.** In three separate experiments (E11, E13, E15), disagreement looked predictive only until the day's overall sentiment was controlled for.

---

## 2. Grades so far

| Deliverable | Score | Grader's comments |
|---|---|---|
| Proposal (Sep 10) | — | Points lost mainly on related work and novelty |
| Midterm presentation (Oct 20) | 4.48 / 5 | Full marks on clarity; prior work 0.92/1, progress 1.77/2, Q&A 0.79/1 |
| Midterm report (Oct 27) | **7.25 / 8 (90.6%)** | Praised: related work, a well-specified pipeline, an honest negative result, a clear redesign, an explicit feedback response, dated milestones. Asked for: (1) split the intro into motivation, research questions and method; (2) say how the small human-annotation study will be interpreted; (3) report results without Tesla, since it dominates the data |

Points (2) and (3) are already handled in the analyses below: the interpretation rules for the human labels were fixed before any human-vs-model comparison was run (§14), and every result has a without-TSLA version.

---

## 3. The project and its two research questions

- **Question.** When people disagree about a stock on social media, does that predict how much its price will swing the next day? And can a debate between AI agents measure that disagreement better than simply asking an AI?
- **Why volatility, not price direction.** Tweet sentiment predicts price direction only weakly. Finance research links investor *disagreement* to volatility and trading volume (Antweiler & Frank 2004). The target moved from price to volatility after TA feedback on Oct 1 and the TA meeting on Oct 14.
- **RQ1 (measurement):** does a bull/bear debate measure disagreement better than independent sampling (single call, repeated samples, investor personas, no-debate)? Ground truth: human annotators.
- **RQ2 (prediction):** does debate-measured disagreement predict next-day volatility beyond past volatility, the VIX and sentiment?

**Working principles, applied to every experiment from E11 on:**
- Hypotheses, sample and analysis written down in advance (a "pre-registration" file in `project/topic/`).
- The analysis code is first run on **shuffled** data, where no real signal can exist, to check it cannot produce a fake one.
- The real data is analysed **once**. Every result is reported, including the ones against us.

**Model and compute.** Qwen2.5-14B-Instruct (4-bit), plus Qwen2.5-7B for comparisons, both open source. Early pilots ran on USC's CARC cluster (A40, bf16) and a MacBook; the CARC queue was too slow, so all later runs used Haosen's RTX 4070 Ti with Ollama (14B at 4-bit, 7B at 8-bit). No paid APIs. Decoding at temperature 0 with a fixed seed, except where sampling was the point.

---

## 4. Data

### 4.1 Original dataset: equinxx (Kaggle / HuggingFace mirror)

80,793 tweets, 25 tickers, 2021-09-30 to 2022-09-29. Prices from Yahoo Finance (6 stocks + SPY + VIX).

| Cleaning step | Tweets left |
|---|---:|
| Raw | 80,793 |
| Keep 6 usable tickers (TSLA, AAPL, AMZN, NIO, META, AMD) | 54,566 |
| Drop exact duplicates within a ticker | 54,387 |
| Keep tweets that mention the company (cashtag or name) | 53,449 |
| Drop near-duplicates within a stock-day | **53,356** |

- Text repair (garbled characters, HTML entities) was needed in 45.4% of tweets.
- Each tweet belongs to the **first market close after it was posted** (4 PM ET), so everything used "on day t" was known before day t's close.
- **Analysis universe:** stock-days with ≥ 10 kept tweets → **856 stock-days** (49,923 tweets). E13 widened this to ≥ 5 tweets → **1,249 stock-days**.

| Ticker | Kept tweets | Stock-days ≥ 10 tweets | Median tweets/day |
|---|---:|---:|---:|
| TSLA | 37,136 | 253 | 114 |
| AAPL | 4,717 | 186 | 14 |
| AMZN | 3,677 | 133 | 10 |
| NIO | 2,885 | 114 | 9 |
| META | 2,746 | 89 | 7 |
| AMD | 2,195 | 81 | 7 |

**Data-quality findings** (not reported by earlier users of this dataset):
- **PG and MSFT tweets are copies of AMZN's**: 4,080 identical tweets each; 90% of "PG" tweets mention Amazon, 0.7% mention Procter & Gamble.
- **"TSM" is almost entirely an esports team**: only 2.0% of 10,995 TSM tweets are about the chip maker.
- 6,948 tweet texts appear under more than one ticker.
- TSLA dominates: about 30% of stock-days and most tweets.

### 4.2 New, independent dataset (E15): Kaggle "Tweets about the Top Companies from 2015 to 2020"

Metin et al., IEEE Big Data 2020; CC0 licence, directly downloadable. Cleaned with exactly the same rules (GOOG and GOOGL merged).

| Cleaning step | Tweet-company rows |
|---|---:|
| Raw | 4,288,706 |
| Drop exact duplicates | 3,797,911 |
| Mentions the company | 3,768,619 |
| Inside fully covered trading days (2015-01-05 to 2019-12-31) | 3,766,454 |
| Drop near-duplicates → **kept** | **3,451,102** |

- **6,285 stock-days** (5 stocks × 1,257 trading days), every one with ≥ 10 tweets; 6,148 have > 100. Median tweets per day: AAPL 708, TSLA 484, AMZN 425, GOOGL 345, MSFT 200.
- Many bot tweets: 20.4% list ≥ 5 tickers (price alerts, "trending tickers").
- 110 earnings dates (4 per company per year), all after the close.
- This crowd is far more balanced than equinxx: average LEAN +0.16, and 29.4% of days lean bearish (almost none in equinxx).

### 4.3 Outcome and controls

- **Volatility:** daily Parkinson estimator from the high and low, σ = √((ln(High/Low))² / (4 ln 2)). Target = log σ on the **next** trading day. Secondary targets: next-day log trading volume, average log volatility over the next 5 days.
- **Controls** (final form, E13 on): stock fixed effects, today's log σ, its 5- and 22-day averages (HAR terms), log VIX, log(1 + tweet count), earnings-reaction day today / tomorrow, and the day's sentiment (LEAN, and in E15 also |LEAN| and STANCE). Standard errors clustered by day.
- **"Abnormal" measures:** each measure minus its own stock's average over the previous ≤ 22 sample days (at least 5), using past data only. This removes each stock's long-run crowd tone (e.g. NIO's crowd is almost always bullish).

---

## 5. Phase 1 (E1–E10): baseline, FinBERT, pilots, validity checks

### 5.1 Volatility baseline on held-out days
First 70% of trading days for fitting, last 30% held out (train 662 / test 194 stock-days, cut at 2022-06-14).

| Model | R² train | **R² test** |
|---|---:|---:|
| B0: stock effects + today's volatility | 0.492 | 0.429 |
| B1: + VIX + tweet count | 0.544 | 0.438 |
| B2: + weekly and monthly volatility (HAR) | 0.562 | **0.495** |

Market information alone explains about half of tomorrow's volatility. (The "R² ≈ 0.54" quoted at the Oct 14 TA meeting was B1's *training* R².)

### 5.2 FinBERT disagreement (traditional NLP baseline)
FinBERT scored all 49,923 tweets: 10.4% positive, 13.3% negative, **76.3% neutral**. Several daily disagreement versions were added to the baseline. Best result: test R² 0.438 → 0.449, but the coefficient is **negative** (more disagreement → lower volatility, the opposite of theory) and not significant. **A standard sentiment model's disagreement adds nothing.**

### 5.3 "No stance" is not "maximum disagreement"
The per-tweet score d = 1 − |2c − 1| (c = probability the author is bullish) is highest at c = 0.5. But c = 0.5 happens both when a tweet is genuinely torn and when it says nothing about the stock. FinBERT gives c ≈ 0.5 to its 76% neutral tweets, so its D_prob correlates 0.61 with the neutral share. **Fix used from then on:** first ask whether the tweet takes a stance, and measure disagreement on stance tweets only. The model finds only 13% (7B) to 23% (14B) of tweets take a stance.

### 5.4 Debate pilots

| Run | Tweets | Model | Debate overturns the single call's side | Debate vs single call (Spearman) |
|---|---:|---|---:|---:|
| v1 (CARC, Oct 14) | 50 | 7B bf16 | 24% | 0.48 |
| v2 (Mac) | 200 | 7B 4-bit | 26% | 0.50 |
| v2 (4070 Ti) | 500 | 7B 8-bit | 24% | 0.40 |
| v2 (4070 Ti) | 500 | 14B 4-bit | 17% | 0.62 |

- The debate's scores spread over the whole 0–1 range; the main early risk (every tweet gets the same score) did not happen.
- **Independent sampling and personas barely disagree:** 3 samples at temperature 1 were nearly identical (49 of 50 tweets in the lowest spread bin); 3 investor personas disagreed on direction for only 3–14% of tweets.
- Dropped: a 1–7 rating scale (46–50% of answers on one value); token probabilities (overconfident: 46 of 50 near 0 or 1).

### 5.5 Reliability: swapping the order of the two arguments

| Model | Rank correlation, original vs swapped | Tweets that change side | Mean c, bull first → bear first |
|---|---:|---:|---|
| 7B 4-bit (200) | 0.81 (0.88 on stance tweets) | 5% | 0.676 → 0.605 |
| 7B 8-bit (500) | 0.80 | 8% | 0.673 → 0.645 |
| **14B 4-bit (500)** | **0.93** | 10% | 0.615 → 0.578 |

Scores are driven mainly by the tweet. There is a **position bias** (the judge favours whichever argument it reads first, by up to 0.07), fixed from then on by asking in both orders and averaging.

### 5.6 Model size: 7B vs 14B (same 500 tweets)
14B is the better tool: more stable (0.93 vs 0.80), less bunching (most common judge value 20% vs 40% of answers), finds more stance tweets (23% vs 13%). Its debate is also closer to its single call (17% overturned vs 24%), so part of the 7B debate's "difference" was small-model instability. Speed: 500 tweets × 11 calls took 12.9 min (7B) and 18.0 min (14B).

### 5.7 Argument quality (7B, 30 debates checked by hand)
8 of 30 (27%) had an argument that misread the tweet (4) or contradicted itself (4). In 7 of 30 one side refused to argue, which itself signals a one-sided tweet. 11 of 30 judge scores were exactly 0.85.

### 5.8 Small pre-check against volatility (training days only)
30 days where tomorrow's volatility was much higher than the baseline predicted vs 30 where it was much lower; 406 tweets. Using all tweets, no method separates the groups. On stance tweets, the debate's disagreement was a bit higher before surprises (0.41 vs 0.30; r = 0.28, p = 0.16, 35 days), and the gap shrank as data was added (r 0.37 → 0.33 → 0.28). **No clear link.**

---

## 6. First full run and first main test — voided, and why

- **Run:** 24,421 tweets (up to 50 per stock-day, all 856 stock-days). 14B: 5,386 stance tweets (22%), 86,544 calls, about 4 h. 7B: 3,233 stance tweets (13%), 71,473 calls, about 2 h.
- **First measure:** for each stock-day, the average of d over its stance tweets.
- **Result:** on the 194 held-out days, **no disagreement measure improved on B2** (test R² 0.495), for either model or any arm. 14B debate: test R² 0.488, ΔMSE −0.0016 [−0.0035, 0.0002]. The same held on days with ≥ 5 or ≥ 8 stance tweets, without TSLA, and with volume as the target.
- **Diagnosis — the measure did not match the concept.** "Disagreement" means *different investors hold different views*. The first measure averaged *how ambiguous each tweet is*, and the two can be opposites:

| One day's 4 tweets | c per tweet | First-version D | Investors' actual disagreement |
|---|---|---:|---:|
| 2 strongly bullish + 2 strongly bearish | 0.95, 0.95, 0.05, 0.05 | 0.1 (low) | maximal |
| 4 ambiguous ("earnings great, but valuation insane") | ≈ 0.5 each | ≈ 1 (high) | small |

  Evidence: the first D did not even track *today's* market (ρ = −0.04 with today's volatility). Side finding: the *share* of stance tweets does track today's volatility (ρ = 0.36).
- **What stayed valid:** all tweet-level scores, the baseline, FinBERT, pilots and reliability results. The voided test is reported openly, and the redesigns below were made after seeing it.

---

## 7. E11: disagreement between tweets (equinxx, 856 stock-days)

**Design.** Each stance tweet is classified bullish (c > 0.5) or bearish (c < 0.5) by each method (c = 0.5 not counted); the day's disagreement is the Antweiler–Frank index √(1 − B²), B = (bullish − bearish) / (bullish + bearish). Run on all 49,923 tweets (95,363 calls; 11,723 stance tweets, 23%). Methods: debate (both argument orders averaged), single call, 3 personas, FinBERT; Holm correction over the four.

Before the analysis we noticed that 92.5% of 14B stance tweets are bullish and 71% of stock-days have only one direction (index = 0). So we added, in advance, a robustness check controlling for the day's net bullishness B.

| Test | Debate | Single call | 3 personas | FinBERT |
|---|---|---|---|---|
| **Main test:** t (Holm p) | 2.10 (0.071) | 2.53 (**0.035**) | 2.62 (**0.035**) | −0.20 (0.84) |
| In-sample ΔR² (baseline 0.557) | 0.0019 | 0.0027 | 0.0032 | 0.0000 |
| Debate and single call together | debate t 0.24 | single t 1.36 | | |
| Rolling monthly forecast ΔMSE | −0.0005 [−0.0024, +0.0015] | −0.0008 [−0.0036, +0.0020] | −0.0006 [−0.0039, +0.0027] | −0.0005 |
| 70/30 test R² (baseline 0.489) | 0.485 | 0.480 | 0.477 | 0.489 |
| **Controlling for net bullishness B** | **0.70** | 1.70 | 1.72 | −0.06 |
| Only days with ≥ 5 stance tweets | 0.81 | 1.76 | 1.76 | −0.37 |
| Without TSLA | 1.90 | 1.99 | 2.21 | 0.14 |
| Next-day volume / 5-day volatility | 1.34 / 0.50 | 1.53 / 0.82 | 1.47 / 0.87 | −0.12 / 1.26 |

**Reading.**
1. A small positive in-sample link; single call and personas passed correction, debate did not, FinBERT shows nothing.
2. **No out-of-sample gain**: adding disagreement made forecasts slightly worse.
3. The link largely disappears once the day's overall bullishness is controlled. It looks more like "bearish voices appeared today" than disagreement itself.
4. Debate adds nothing beyond the single call (t 0.24); the two agree on direction for 96.6% of stance tweets, so tweet-level debate has little room to differ.

---

## 8. E13: stock-day debate (equinxx, 1,249 stock-days)

**Why.** In E11 the debate only judged single tweets, which are mostly clear-cut, and the index was tangled with overall sentiment. E13 moves the debate up to the **stock-day**: the model reads up to 30 of the day's tweets (random sample, seed 0, in posting order) and answers **SPLIT** (how divided are the authors, 0–100) and **LEAN** (bullish vs bearish, 0–100) as separate questions, so sentiment can be controlled.

- **Debate (6 calls/day):** a bull agent and a bear agent each write the strongest case (≤ 120 words, citing tweets, and told to say so plainly if few tweets support their side); a judge reads the tweets plus both cases and answers SPLIT and LEAN, each in both argument orders.
- **No debate (4 calls/day):** the same questions straight from the tweets, in both tweet orders.
- Sample: 1,249 stock-days with ≥ 5 tweets (the 856 from E11 plus 393 non-TSLA days with 5–9 tweets). Controls as in §4.3 including earnings days and LEAN.

| Test | Result |
|---|---|
| **H1 main:** abnormal debate SPLIT → next-day volatility | +0.012 per SD [−0.010, +0.034], t 1.08, **p 0.28**, ΔR² 0.0004 |
| H1 secondary (Holm) | no-debate SPLIT t 0.39; tweet-level spreads: debate 0.79, single 0.93, personas 1.15, FinBERT −0.65; all Holm p = 1.00 |
| Out-of-sample (rolling monthly) | debate −0.00013 [−0.0012, +0.0009]; no debate −0.00038: no gain |
| **H2a main:** debate beyond no-debate | t 1.08, **p 0.28** (reverse: t −0.04) |
| H2b: Diebold–Mariano | p 0.63 |
| Robustness (H1 t) | level instead of abnormal 0.43; 856 days 1.08; day fixed effects 0.14; without earnings days 0.79; **without TSLA 0.60**; **without LEAN 1.97**; by stock −0.47 to 1.41 |
| Secondary targets | volume: debate t 0.94, no debate 1.82; 5-day volatility: debate 1.14, no debate 2.44 (uncorrected, one of four secondary tests) |

**Measurement (no prices involved).**
- Order stability: SPLIT 0.88 (debate) / 0.83 (no debate); LEAN 0.97 / 0.92.
- Re-measured with a different 30-tweet sample (100 days): 0.58 (debate) / 0.63 (no debate) — sampling noise is large.
- Debate vs no-debate SPLIT: 0.68. SPLIT vs |LEAN|: −0.49 / −0.32.
- The bear side conceded "the tweets don't support this side" on 59.4% of days (bull side 16.4%). When either side conceded, debate SPLIT averaged 0.14, otherwise 0.41: the judge does use the arguments.

**Reading.** Neither hypothesis holds. Without the sentiment control, t is close to 2: again the apparent signal is sentiment. E11's marginally significant tweet-level results drop to t 0.9–1.2 with earnings and sentiment controls. Because of the measurement noise (retest 0.58), this null is weaker than it first looked; that motivated E14 and E15.

---

## 9. E14: a second, more stable version of the measure (measurement only)

**Goal.** Reduce sampling noise before the confirmation test, choosing the new version by a rule fixed in advance, without looking at volatility.
- **v2:** average the readings from **m independent 30-tweet samples** (sample 0 = v1; extra samples use seeds 2 and 3, one order each, alternating to cancel position bias).
- **STANCE** (new): "What share of these tweets state or clearly imply a view…?" — so "nobody takes a side" and "everyone agrees" can be told apart.
- **Rule:** the smallest m whose debate-SPLIT retest reaches 0.75. Evaluated on 100 equinxx days (77 TSLA).

| Retest Spearman | m = 1 | m = 2 | m = 3 | m = 3, days ≥ 100 tweets |
|---|---|---|---|---|
| **Debate SPLIT** | 0.58 | 0.74 | **0.83** [0.75, 0.88] | 0.85 |
| No-debate SPLIT | 0.63 | 0.66 | 0.68 | 0.61 |
| Debate LEAN | 0.71 | 0.81 | 0.89 | 0.91 |
| No-debate LEAN | 0.72 | 0.81 | 0.90 | 0.84 |
| STANCE | 0.51 | 0.65 | 0.71 | 0.64 |

→ **v2 frozen with m = 3.**

**Other findings.**
- More samples help debate a lot (0.58 → 0.83) and no debate barely (0.63 → 0.68). On this dataset, at m = 3, debate was clearly more stable — but see §11: this did not carry over to E15.
- STANCE is nearly unrelated to SPLIT (−0.12 to −0.16).
- **7B cannot make the SPLIT judgment.** 7B and 14B SPLIT correlate −0.25 (LEAN agrees, 0.78). 7B ignores the bear side's concession (SPLIT 0.53 vs 0.57, against 14B's 0.17 vs 0.52); its SPLIT rises with one-sidedness (+0.54 with |LEAN|, 14B −0.83); its no-debate SPLIT is nearly constant. Against an independent signal (FinBERT's share of bearish tweets): 14B 0.44, 7B −0.13. SPLIT needs a capable enough model; 14B passes these checks.

---

## 10. E15: confirmation on a new, independent dataset (6,285 stock-days)

**Design.** All prompts frozen (v1 = E13, v2 = E14). The new data was not looked at (no volatility, no model scores) while designing. 177,083 model calls, about 31.5 hours on the 4070 Ti. Controls as in §4.3 including LEAN, |LEAN| and (for v2) STANCE. Holm correction within each family of two tests.

**Power (simulated on the real E15 sample).** Smallest true ΔR² detectable with 80% power: about 0.0009 (v2) and 0.0012 (v1) — four to five times the power of E13. (Later corrected for the reliability actually seen at the level the regression uses: about 0.0015 for v2 and 0.003 for v1; see §11.)

| Test | v1 (one sample) | v2 (three samples + STANCE) |
|---|---|---|
| **H1 main:** abnormal debate SPLIT | +0.012 [−0.001, +0.024], t 1.86, **Holm p 0.127** | +0.002 [−0.010, +0.014], t 0.35, **Holm p 0.729** |
| H1 secondary: no-debate SPLIT | t 1.85, Holm p 0.130 | t 0.27, Holm p 0.787 |
| Share of SPLIT left after the controls | debate 63.5% | debate 64.6% |
| Out-of-sample (rolling monthly, 5,030 days) | R² 0.5483 → 0.5485; MSE gain +0.00005 [−0.00012, +0.00024] | R² 0.5508 → 0.5505; −0.00009 |
| **H2a main:** debate beyond no-debate | t 1.55, **Holm p 0.243** | t 0.52, **Holm p 0.604** |
| H2b: Diebold–Mariano | p 0.35 | p 0.38 |
| **Without LEAN and \|LEAN\|** | **t 4.18** | **t 2.69** |
| Strict E13 replication (LEAN only) | t 2.18, p 0.029 (descriptive, outside the correction family) | — |
| Next-day volume | t 1.30, p 0.195 | t −0.26 |
| 5-day volatility | t 1.74 | t −0.19 |

**Robustness** (H1 t, v1 / v2): level instead of abnormal 2.55 / 0.12; day fixed effects 1.37 / −0.55; without earnings days 1.90 / 0.45; **without TSLA 1.19 / 0.31**; 2015–17 0.55 / −0.55; 2018–19 1.87 / 1.00. By stock (v1): AAPL −0.41, AMZN 2.52, GOOGL 1.59, MSFT −0.47, TSLA 1.56. With bot tweets removed (2,000 days): t 1.36 → 1.31.

**Measurement:** v1 vs v2 debate SPLIT 0.80; debate vs no debate 0.74 (v1) / 0.82 (v2); SPLIT vs |LEAN| −0.41; SPLIT vs STANCE 0.55.

**Reading.**
1. **H1 fails** on both versions, with no out-of-sample gain. This is a well-powered null: any effect beyond sentiment is around ΔR² 0.002 or smaller.
2. **H2a fails:** debate carries no predictive information beyond no-debate.
3. **The signal is sentiment, for the third time:** t 4.18 without the sentiment controls, gone with them.
4. **Removing TSLA does not change anything.**
5. v1 came closer to significance than the more precise v2, the opposite of what a real disagreement signal would produce.

---

## 11. Measurement cost, reliability and error analysis (no prices involved)

### 11.1 Cost
Tokens per call: bull case 1,493, bear case 1,477, judge 1,650, direct question 1,382. **One debate reading = 4,621 tokens over 3 calls; one direct reading = 1,382 tokens over 1 call → debate costs 3.3×.**

### 11.2 Reliability: debate's advantage holds only on the first dataset

| Equinxx (E14 days) | Samples | Calls | Retest |
|---|---:|---:|---|
| Debate | 1 | 3 | 0.63 |
| Debate | 3 | 9 | **0.83** |
| No debate | 1 | 1 | 0.54 |
| No debate | 3 | 3 | 0.66 |

At equal cost (3 calls each), 0.63 vs 0.66: no difference.

| E15 (6,282 days), retest between two independent samples | Debate | No debate |
|---|---:|---:|
| All stocks pooled | 0.53 | **0.70** |
| Within each stock | 0.30 | **0.43** |
| **Abnormal, as used in the regression** | **0.24** | **0.33** |
| TSLA only | 0.21 | **0.56** |
| Same sample, two orders | 0.88 | 0.87 |

**On E15, no debate is more stable and costs a third as much.** Both are stable when only the order changes, so the instability comes from which 30 tweets are drawn. Note how far reliability falls at the level the regression uses (0.24): pooled numbers had made the early power estimates too optimistic.

### 11.3 Error analysis: the 20 days where debate and no-debate differ most
(Read by hand by Claude, not reviewed by a person.)
- **All 20 are strongly bearish days**, 17 of them TSLA (mostly 2018–19). Debate gives SPLIT 0.08–0.27 (the bull side opens by conceding the tweets don't support it, so the judge calls it near-consensus); no debate gives 0.70–0.82 ("highly divided"). Example, TSLA 2018-04-17: mostly short-sellers' bearish tweets, a few bullish ones and some open bull-vs-bear sniping; debate 0.05, no debate 0.85. Which is right depends on what "divided" means.
- **Asymmetry** across all 6,285 days:

| Days | n | Debate SPLIT | No-debate SPLIT | Bull side concedes | Bear side concedes |
|---|---:|---:|---:|---:|---:|
| Strongly bearish (LEAN < −0.5) | 729 | 0.37 | **0.59** | 88% | 1% |
| Neutral (\|LEAN\| < 0.2) | 1,042 | 0.46 | 0.44 | 16% | 30% |
| Strongly bullish (LEAN > 0.5) | 733 | **0.10** | 0.31 | 1% | 73% |

  No debate treats bearish days as more divided (a plausible reason: the crowd usually leans bullish, so bearish voices read as conflict). Debate treats both directions symmetrically.
- **Debate scores are nearly binary:** 61% fall in 5–20 and 22% in 60–75. It behaves more like an "agreed / contested" classifier than a scale, which partly explains its low single-sample reliability.
- Bots: 1–15 of every 30 tweets are price alerts or ticker lists; median STANCE 0.41.

---

## 12. E16: which part of the debate does the work? (measurement only)

**Design.** 200 E15 stock-days, two tweet samples each, reusing E15's bull and bear arguments, so the only difference between variants is what the judge sees. 2,400 new calls (13 min).

| Variant | Judge sees | Retest [95% CI] | Agreement with full debate | SPLIT when bear concedes / not |
|---|---|---|---:|---|
| both (full debate) | tweets + both cases | 0.52 [0.41, 0.63] | — | 0.147 / 0.396 |
| bear only | tweets + bear case | 0.55 [0.44, 0.66] | 0.84 | 0.158 / 0.256 |
| bull only | tweets + bull case | 0.53 [0.41, 0.63] | 0.82 | 0.193 / 0.326 |
| args only | both cases, **no tweets** | 0.58 [0.48, 0.67] | 0.70 | 0.165 / 0.560 |
| plain (no debate) | tweets only | **0.79** [0.72, 0.84] | 0.62 | 0.305 / 0.537 |

**Reading.**
1. One side's argument works as well as both. The debate structure itself adds nothing measurable; our expectation that "the bear side being forced to look for counter-evidence is the key" was **not supported** (bull-only does just as well).
2. The arguments mainly pass on one message: "this side has no evidence". A judge without the tweets relies on it most (largest concession gap, 0.395); with the tweets, the judge partly corrects for it.
3. Every debate variant is less stable than no debate (0.52–0.58 vs 0.79).
4. Agreement of each variant with the human ratings is in §14.2.

---

## 13. Upper bound: could a perfect measurement help?

**Question (asked by the TA).** Our readings are noisy, and noise shrinks any real effect. If the measurement had no sampling noise at all, how much could it add?

**Method.** Corrected ΔR² = observed ΔR² ÷ reliability, where reliability is the correlation between two independent readings after removing the controls. One-sided 95% upper bound from 2,000 trading-day block-bootstrap draws. The same procedure on shuffled targets gives the bound under "no effect". Fixed in advance, with two amendments agreed before the real run (main bound on debate v1; a permutation test as the decision rule).

| E15 debate v1 (main) | Real data | Shuffled target (no effect) |
|---|---:|---:|
| Observed ΔR² | 0.00027 [0, 0.0011] | 0.00023 |
| Reliability after controls | 0.130 (0.116 on days with ≥ 300 tweets) | same |
| Corrected ΔR² | 0.0021 | 0.0018 |
| **Upper bound (one-sided 95%)** | **0.0088** | 0.0095 |

- Yardsticks (ΔR² of each control added last): log VIX 0.0116; log tweet count 0.00014.
- Secondary bounds: no-debate v1 0.0045, no-debate v2 0.0010; debate v2 and E11 debate not identifiable (reliability too close to zero in > 5% of draws); E11 single call 0.037 (very wide).
- If we read more tweets per day, the observable ΔR² would be at most 0.0012 (1 sample), 0.0027 (3 samples), 0.0058 (≈ all tweets).
- Permutation test: observed 0.00027 vs 95th percentile 0.00045 of 1,000 shuffles, **p 0.122 → the "read all tweets" experiment was not run.**

**Reading.** At most about 0.9% of next-day volatility variance, less than the VIX's marginal contribution, and essentially the same as the bound on shuffled data. The bound is wide because, once sentiment is removed, little stable signal is left in SPLIT and the correction divides by a small reliability. The real data shows no more signal than noise.

---

## 14. RQ1: human labels

### 14.0 How it was set up
- **Two studies:**
  - **E12** — single tweets: 100 tweets from the E11 run, labelled bullish / bearish / no view by 5 annotators. Stratified: 40 where single call and debate disagree (25 opposite sides, 15 where one side gave exactly 0.5), 40 where they agree, 20 the model calls no-stance; deliberately oversampling disagreements and re-weighted to the full population. 54 of 100 are TSLA.
  - **H2c** — whole stock-days: 40 E15 days, each rated by 3 raters on the same three questions the model answers (Divided = SPLIT, Lean, Share = STANCE), reading the same 30 tweets the model read. 20 days where debate and no-debate differ most (17 TSLA) and 20 random (7 TSLA).
- Sheets showed only tweets; no model scores or strata. Everyone worked alone, without AI tools.
- **Interpretation rules fixed in advance** (in response to the midterm feedback), before any human-vs-model comparison:
  - one main comparison per study;
  - a "human ceiling" to read the model against (each annotator scored against the majority of the others);
  - for H2c, no verdict if the raters disagree too much (ICC below 0.50);
  - every result also without TSLA, and with each annotator left out in turn.
- **Shuffled check found a flaw, and it was fixed before the real run.** On shuffled labels, the planned comparisons came out "significant" about 30% of the time instead of 5%, because they reward whichever method shares the humans' *overall* leaning (humans call most tweets bullish; humans rate most days as not very divided). We added a **permutation test** that separates "reads these items better" from "leans the same way as humans". On shuffled data it flagged 4.5% (E12) and 3.5% (H2c), close to the expected 5%. Then the real data was run once.

### 14.1 E12 — single tweets (100 tweets × 5 annotators)

| Item | Result | Reading |
|---|---|---|
| Agreement among humans | Fleiss κ 0.34; 91 of 100 have ≥ 3 of 5 agreeing; 30 unanimous | fair agreement |
| **Main: where the two methods give opposite sides** (15 tweets with a human majority) | single call right on 11 (73%), debate on 4 (27%); sign test p 0.118, permutation p 0.632 | **cannot tell** |
| Same, without TSLA (7 tweets) | single 3, debate 4; p 1.000 | cannot tell |
| Same, leaving out any one annotator | single ahead every time; p 0.39–0.75 | cannot tell; does not depend on one person |
| **Overall direction accuracy** (weighted to all stance tweets) | single 95%, debate 94%; individual annotators 91–96% | **both reach human level** |
| Direction accuracy on the contested tweets only | single 73%, debate 42%; annotators 75–93% | single at the bottom of the human range, debate well below it |
| Stance detection (has a view or not) | model and human majority agree on 73% | — |
| Model's tweet-level disagreement vs human disagreement | Spearman 0.24 for both methods (p 0.021 / 0.033) | weak but real |
| The 15 "one side gave 0.5" tweets | human majority: bullish 5, bearish 3, no view 3, none 4 | descriptive |

### 14.2 H2c — whole stock-days (40 days × 3 raters)

| Item | Result | Reading |
|---|---|---|
| **Agreement among raters (Divided)** | ICC(2,1) 0.15, **ICC(2,3) 0.35**; pairwise rank correlations 0.35, 0.22, −0.05 | **below 0.50 → by the rule fixed in advance, no verdict on which method is closer to humans** |
| Main comparison (20 contested days) | numbers favour debate (closer on 15 of 20 days) | not read, by the rule; also changes depending on which rater is left out |
| Rank correlation with the human average (descriptive) | random 20 days: debate 0.43, no debate 0.40 | descriptive only, and the human average itself is unreliable |
| Without TSLA | only 3 of the 20 contested days remain | comparison impossible |

### 14.3 What RQ1 tells us
- For stance on single tweets, both methods are at human level overall; where they disagree, the sample (15 tweets) is too small to pick a winner.
- People cannot rate "how divided are the authors today" consistently. This matches the low reliability of the model's own SPLIT readings: day-level disagreement is hard to measure, for humans and models alike.

---

## 15. Overall conclusions and lessons

### 15.1 Conclusions
1. **Economic (RQ2).** LLM-measured disagreement does not predict next-day volatility or volume beyond past volatility and sentiment. This holds on two datasets (2021–22 and 2015–19), in every pre-registered test, out of sample, in every robustness check, and with or without TSLA. The reliability-corrected upper bound shows that a better measurement would not change this. A careful, well-powered null result is a legitimate finding and the main story of the project.
2. **Method (RQ1).** Debate costs more than three times as much, is not generally more stable, and is not detectably closer to human judgment. One side's argument does as well as the full debate. Debate does change *what* is measured: it treats bullish and bearish days symmetrically, while a direct question calls bearish days more divided.
3. **Where the apparent signal came from.** In E11, E13 and E15, disagreement looked predictive only until the day's sentiment was controlled for.

### 15.2 Lessons
- **Match the measure to the concept.** Our first test measured how ambiguous each tweet is, not how much investors disagree, and had to be voided.
- **Measure reliability where the analysis uses it.** Pooled reliability (0.5–0.8) looked far better than the within-stock, abnormal reliability the regression actually uses (0.24), and this made early power estimates too optimistic.
- **Check the pipeline on shuffled data, and fix the interpretation rules first.** The shuffled checks caught a comparison that would have rewarded a method's overall leaning rather than its reading.
- **Model size matters for judgment tasks.** 7B could not make the SPLIT judgment at all; 14B could.

### 15.3 Limitations of the completed work
- Social-media crowds lean heavily bullish (92.5% of stance tweets in equinxx), so disagreement and sentiment are hard to separate.
- TSLA dominates equinxx and most of the contested human-label items.
- Quantized models (4-bit 14B); only one model family.
- The human studies are small (100 tweets, 40 days), and for H2c the raters themselves disagree.
- The equinxx test period was looked at once before the redesign; we disclose this, and E15 on fresh data was designed without looking at it.

---

## 16. Next steps: final presentation and final report

With all experiments done, what remains is presenting and writing them up.

| | **Final presentation** | **Final report** |
|---|---|---|
| **When** | In class on **Nov 19, Nov 24, Dec 1 or Dec 3** (4:00–5:50 PM); our slot depends on sign-up | **Tue Dec 15, 6:30 PM** |
| **Weight** | 10% of the course grade | 20% of the course grade |
| **Format** | 5 slides, 6 minutes + 2 minutes Q&A, 2–3 presenters | 8 pages of main text; up to 15 pages with appendix and references |
| **Late days** | Not allowed | **Not allowed** — the deadline is hard |
| **What it should cover** | Main takeaway; brief motivation and background; the key insight that overcomes prior limitations; the technical details behind it; what remains before the final report. Graded on clarity, completeness and quality | A revision of the midterm report that incorporates its feedback, plus: how the experiments were run, which hypotheses they tested, how result quality was evaluated, the results, whether the hypotheses held, the main takeaways, what we would do next, and the new questions the work raises |

**Final presentation**
- Slot sign-up has not opened yet. At the midterm, slots were first come, first served, so we will sign up as soon as it opens.
- At the midterm, slides were due at 4 PM the day before the presentation (in the shared deck and on Brightspace). Expect the same unless the course announces otherwise.
- To decide: who presents (2–3 people) and what goes on the 5 slides.

**Final report**
- Section assignments will follow in a separate message.
- The midterm feedback must be visibly addressed:
  1. split the introduction into motivation, research questions and method;
  2. describe how the human annotation was interpreted — the rules fixed in advance in §14.0;
  3. report results without TSLA — already available for every analysis (§7, §8, §10, §14).
- Please write your section in your own words, using this document as background.

---

## 17. Where to find things

| What | File |
|---|---|
| Phase 1 results | `project/topic/2026-10-18-pre-meeting-results.md`, `2026-10-20-progress-brief-for-team.md` |
| Voided first test and E11 | `project/topic/2026-10-20-main-experiment-redesign.md` |
| E13 / E14 / E15 / E16 | `project/topic/2026-10-20-e13-prespec.md`, `2026-10-21-e14-prespec.md`, `2026-10-21-e15-prespec.md` (data: `2026-10-21-e15-data.md`), `2026-10-23-e16-prespec.md` |
| Cost, reliability, error analysis | `project/topic/2026-10-23-measurement-cost-and-errors.md` |
| Upper bound | `project/topic/2026-10-28-upper-bound-prespec.md` |
| Human labels (RQ1) | `project/topic/2026-11-09-rq1-annotation-prespec.md`; sheets in `project/annotation/` |
| Midterm feedback | `project/topic/2026-11-07-midterm-report-feedback.md` |
| Raw outputs | `project/code/analysis/results/` (e.g. `e11_…txt`, `e13_…txt`, `e14_…txt`, `e15_…txt`, `e16_…txt`, `cost_reliability.txt`, `upper_bound.txt`, `rq1.txt`) |
| Midterm report source | `project/report/midterm/` (also on Overleaf) |
