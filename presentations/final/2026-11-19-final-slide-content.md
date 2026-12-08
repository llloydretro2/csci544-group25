# Group 25 final presentation — content of every slide (v1, 2026-11-13)

What each slide shows, the full numbers behind it, and the details held back for Q&A.
This is a reference sheet, **not a speaking script**.

- Editable deck (Claude Slides artifact, private until shared): https://claude.ai/artifact/NYJqvnW5p81RFKR4G1eqwC
- Image export with speaker notes: `2026-11-19-final-group25-v1.pptx` (same folder)
- Main source for every number: `project/topic/2026-11-10-results-summary-for-team.md` ("results summary §N" below); RQ1 raw output: `project/code/analysis/results/rq1.txt`

## Format and grading (Piazza @273, 2026-11-11)

- **Timing:** 5 min talk + 1 min Q&A, hard stop at 5 min (content not presented is not graded). Group 25 is slot 9 on Thu 11/19.
- **Deadline:** slides go into the shared deck 24 h before the slot, i.e. by **Wed 11/18, 4:00 PM**. The shared-deck link has not been posted yet.
- **Rubric (10 points):**

  | Item | Points | Slides that answer it |
  |---|---:|---|
  | Clarity (problem, motivation, input/output) | 1 | 2–6 |
  | Novelty (named prior work, what is new) | 1 | 2–4, 14 |
  | Progress since the midterm (against the midterm plan) | 2 | 6 |
  | Results (setup, at least one meaningful baseline) | 3 | 8–13 |
  | Analysis and takeaways (ablations, error analysis, limitations) | 1 | 9, 10, 13, 14 |
  | Presentation (within 5 min, not text-heavy) | 1 | — |
  | Q&A | 1 | Q&A notes below |

- **Timing status:** the slides are deliberately comprehensive (team decision, 2026-11-13). The per-slide speech budgets in the speaker notes add up to 345 s (5:45), already over the 5-minute stop before slide changes; the talk must skip detail, and the budgets need cutting when the presenters rehearse.

## Terms used throughout

- **Stock-day:** one stock's tweets on one trading day, posted before the 4 PM close.
- **SPLIT:** the judge's 0–100 rating of how divided the tweet authors are that day (the disagreement measure).
- **LEAN:** the judge's 0–100 rating of whether the authors lean bullish or bearish (the sentiment measure). |LEAN| = how one-sided the day is.
- **Debate:** a bull agent and a bear agent each write the strongest case (≤ 120 words) from the same ≤ 30 tweets, **one round, without seeing each other**; a judge checks both cases against the tweets and gives SPLIT and LEAN, in both argument orders, averaged.
- **No debate:** the judge answers the same two questions straight from the tweets. **Single call:** one direct question per tweet. **3 personas:** three investor personas (day trader, long-term investor, bank risk analyst), each asked once per tweet.
- **VIX (CBOE Volatility Index):** the market's "fear gauge".
- **R² (coefficient of determination):** the share of the day-to-day ups and downs in tomorrow's volatility that a forecast explains (0 = nothing, 1 = perfect). **ΔR²:** the extra share added by disagreement.
- **t-statistic:** how far an effect is from zero, in standard errors; |t| > 1.96 ≈ p < .05. **Holm correction:** adjusts p-values when several measures are tested at once.
- **ICC (intraclass correlation):** how well raters agree with each other (0 = not at all, 1 = perfectly).
- **Stability (retest reliability):** the correlation between two readings of the same days, each from a different random 30-tweet sample (Spearman rank correlation; 1 = same ranking of days both times).
- **Datasets (both Kaggle):** **equinxx** "stock tweets for sentiment analysis and prediction", 2021–22, 6 usable stocks, 1,249 stock-days (856 with ≥ 10 tweets); **Top Companies** "Tweets about the Top Companies from 2015 to 2020", 2015–19, 5 stocks (AAPL, AMZN, GOOGL, MSFT, TSLA), 6,285 stock-days, prompts frozen before it was looked at.
- **Model:** Qwen2.5-14B-Instruct, 4-bit, one local GPU, temperature 0; no paid API.
- **Experiments:** E11 (tweet-level disagreement, equinxx), E12 (human labels, single tweets), E13 (stock-day debate, equinxx), E14 (more stable v2 measure), E15 (pre-registered confirmation, Top Companies), E16 (which part of the debate matters), H2c (human ratings of whole days), upper bound.

## Slide order

| # | Footer | Slide id | Title | Section |
|---:|---:|---|---|---|
| 1 | — | cover | Debating Sentiment, Forecasting Stocks… | cover (not presented) |
| 2 | 1 | background | Setting: today's tweets, tomorrow's market | intro |
| 3 | 2 | gaps | Two gaps motivate our study | intro |
| 4 | 3 | problem | How we differ from prior work | intro |
| 5 | 4 | rq1 | Is the debate a better measuring tool? | research questions |
| 6 | 5 | rq2 | Does disagreement predict tomorrow's volatility? | research questions |
| 7 | 6 | midterm | Since the midterm: we fixed what we measure | bridge into results |
| 8 | 7 | build | Three design choices behind our measure | RQ1 results |
| 9 | 8 | stability | Debate costs 3.3× and is not more stable | RQ1 results |
| 10 | 9 | why | Why: the score hinges on whether one side gives up | RQ1 why |
| 11 | 10 | humans | Against human labels, debate shows no edge | RQ1 results |
| 12 | 11 | baseline | The bar to beat: market data explain half | RQ2 results |
| 13 | 12 | signal | The "signal" disappears once sentiment is controlled | RQ2 results |
| 14 | 13 | bound | Even a perfect measurement would add at most 0.9% | RQ2 why |
| 15 | 14 | takeaways | Takeaways, limitations and next steps | close |

Story line: setting → gaps → how we differ (method) → RQ1, RQ2 → midterm progress as the bridge → RQ1 results from firmest to softest (build, stability and cost, why, humans) → RQ2 results (baseline, signal, upper bound), each block ending "result → why" → takeaways.

---

## 1 · Cover (not presented)

- Title (registered on the sign-up sheet): "Debating Sentiment, Forecasting Stocks: An Agentic LLM Pipeline for Price and Volatility Prediction".
- Team: Mike Arguelles · Haosen Cao · Kevin Kuo · Will Liao · Nikita Shenoy · Mario Vigil. CSCI 544 · Final presentation · Nov 19, 2026.
- **Open:** the title still says "Price and Volatility"; price prediction was dropped after the Oct 1 TA feedback. Keep (matches the sign-up sheet) or retitle.

## 2 · Setting: today's tweets, tomorrow's market (p.1)

**Purpose.** Set the scene before any problem: what the input is, what is forecast, and where the signal is believed to be.

**On the slide.**
- **Setting:** one stock-day ($TSLA, day t) = hundreds of tweets from retail investors posted before the 4 PM close.
- **Two ways to read the crowd:**
  - average sentiment → price direction on day t+1: close to a coin flip, LLMs reach about 50–53%;
  - how divided the crowd is → volatility on day t+1: a documented link (Antweiler & Frank, 2004: message-board disagreement goes with trading volume, and activity predicts volatility).
- **Prior work — LLM agents already measure disagreement:**
  - The Market's Mirror ('25): 216 investor personas read news headlines → spread predicts trading volume (also after the model's training cutoff);
  - Wang & Zhang ('26): bull / neutral / bear stance agents read Chinese stock comments → spread predicts volume;
  - Cheng, Hu & Li ('26): disagreement across 6 LLM providers → volume or returns.

**Q&A backup.** The 87% "Twitter mood" result (Bollen et al. 2011) did not replicate (Lachanski 2017). Two of the prior papers were read as abstracts only (SSRN gate).

**Open (CHECK).** Source for the "50–53%" direction figure; Cheng, Hu & Li's exact target (volume or returns).

Sources: TA meeting script 2026-10-14 (literature pages); midterm report §2.

## 3 · Two gaps motivate our study (p.2)

**Purpose.** The motivation for the study: two gaps in prior work, both leading to one test.

**On the slide.**
- **Gap 1 — debate is used to decide, not to measure.** TradingAgents uses a bull–bear debate to make buy/sell decisions; disagreement studies poll agents A, B, C and take the spread. No one has used the debate to **measure** how divided investors are → we use the debate as a measuring tool.
- **Gap 2 — debate may add nothing beyond voting.** Debate or Vote (NeurIPS 2025): at an equal number of calls, debate's gain ≈ several calls + majority vote. If the discussion adds little, debate costs more calls for the same answer → compare it fairly with the same model answering independently (single call, no debate, 3 personas).
- **Both gaps lead to one test:** is a debate a better measure of disagreement than independent answers?

Sources: TA meeting script 2026-10-14 (TradingAgents, Debate or Vote); midterm report §2 (choi2025).

## 4 · How we differ from prior work (p.3)

**Purpose.** Show the method by contrast with prior work; mark the three differences (the Novelty point).

**On the slide.** Two parallel pipelines.
- **Prior work** (The Market's Mirror, Wang & Zhang): input = headlines or stock comments → personas or stance agents, each answers alone (e.g. A bullish, B bullish, C bearish) → disagreement = spread of their answers → predicts trading volume; no human check.
- **Ours:** input = ≤ 30 tweets on one stock-day → bull agent and bear agent (same tweets, opposite sides, one round) → judge checks both cases against the tweets and gives SPLIT 0–100 (how divided?) and LEAN 0–100 (bullish or bearish?) → predicts next-day volatility; checked against human raters.
- **Three differences** (numbered on the slide): ① a debate and a judge instead of independent answers; ② volatility as the target; ③ validated against human raters.

**Speaker-note points.** The judge gives LEAN separately, so sentiment can be controlled (a design detail, not claimed as novelty).

**Q&A backup.**
- The debate is one round: the two agents do not see each other's case; say so if asked about "debate".
- Per stock-day the full design uses 6 calls with debate vs 4 without (two questions, both orders).
- Do not claim the prior methods are flawed: two were read as abstracts only.

Sources: midterm report §2 (Related Work, last paragraph) and §3; results summary §8; prompts in `code/carc/e13_day_run.py`.

## 5 · RQ1: Is the debate a better measuring tool? (p.4)

**On the slide.**
- **The same tweets, read four ways** (same model for all): **Debate** (bull and bear cases, then a judge) vs **No debate** (judge answers straight from the tweets), **Single call** (one direct question per tweet), **3 personas** (three investor types, each asked once).
- **Judged by three yardsticks**, in the order the results follow:
  - **Stability:** same answer from another sample of that day's tweets? (two 30-tweet samples per day);
  - **Cost:** tokens per reading (the debate needs extra calls for the two cases);
  - **Humans:** does it match what people judge? (100 tweets × 5 raters; 40 stock-days × 3 raters).
- All methods run on Qwen2.5-14B-Instruct (4-bit, one local GPU, temperature 0).

Sources: midterm report §1 (RQ1); results summary §2, §5.1, §7, §11, §14.

## 6 · RQ2: Does disagreement predict tomorrow's volatility? (p.5)

**On the slide.**
- **Already known on day t:**
  - past volatility (last 1, 5, 22 days);
  - VIX (the market's fear gauge);
  - tweet count (how much people post);
  - sentiment (LEAN: bullish or bearish).
- **+ add disagreement** (SPLIT: how divided) **?** → **forecast:** volatility on day t+1 (how far the price swings that day, from its high and low).
- **How we test:** disagreement's weight must be above 0, and the forecast must improve on days it was not fitted on. Two Kaggle datasets: equinxx, 2021–22 (6 stocks, 1,249 days) and Top Companies, 2015–19 (5 stocks, 6,285 days, test fixed in advance).

**Q&A backup.**
- Regression: log σ(t+1) = past volatility (1/5/22 days) + VIX + tweet count + LEAN (+ |LEAN| in E15) + γ·SPLIT(t).
- Test γ > 0 (Holm-corrected) and out-of-sample R².
- σ = log Parkinson volatility from the day's high and low.

Sources: midterm report §1 (RQ2); results summary §3, §4, §5.1, §10.

## 7 · Since the midterm: we fixed what we measure (p.6)

**Purpose.** The 2-point "progress since the midterm" item, and the bridge into the results.

**On the slide.**
- **Left — the change and why:**
  - **Midterm:** average how ambiguous each tweet is, d = 1 − |2c − 1| (c = the judge's probability the tweet is bullish).
  - **Problem:** an ambiguous tweet ≠ investors who disagree. The first full test was voided; nothing beat the baseline (test R² 0.495).
  - **Now:** the debate reads the whole stock-day → SPLIT, with sentiment controlled, plus a second, independent dataset (Top Companies, 2015–19).
- **Right — midterm plan → done, in the order we report it** (p.7 first recaps how the measure was built):
  - **RQ1:**
    - stability and cost (two tweet samples per day, tokens per reading, E14) → p.8;
    - why: which part of the debate matters (E16, error analysis of the 20 most different days) → p.9;
    - human labels (100 tweets × 5 raters, 40 days × 3 raters) → p.10.
  - **RQ2:**
    - full run + main test vs baselines (49,923 tweets; 1,249 + 6,285 stock-days; E11, E13, E15) → p.11–12;
    - upper bound (corrects for noise in our readings) → p.13.
  - **Added beyond the plan:** v2 measure (E14), Top Companies dataset (E15), part-by-part test (E16).

**Notes.**
- The midterm plan's context ablation (Mario) was dropped for lack of time and has been removed from the deck (decision 2026-11-13). If asked, say so plainly.
- Why the first measure failed: four tweets at c = 0.95, 0.95, 0.05, 0.05 give a low first-version D (0.1) although investors are maximally split; four ambiguous tweets give a high D (≈ 1) although they barely disagree. The first D did not even track today's volatility (ρ = −0.04).

Sources: results summary §6, §8, §10, §11, §13, §14; midterm slide 2.

## 8 · Three design choices behind our measure (p.7)

**Purpose.** Before any test, show that the measure itself was built carefully (pilots on 50–500 tweets; each fix was kept in the later experiments).

**On the slide** (problem → fix → evidence):

1. **No view ≠ divided.** A tweet that takes no side was scored as if it were torn. **Fix:** count only tweets that take a side; a day where no one does scores 0. Only about 23% of tweets take a side (14B).
2. **Order bias.** The judge leans toward whichever argument it reads first. **Fix:** run both orders (bull → bear → judge, bear → bull → judge) and average. Swapping the order moved scores by up to 7 points out of 100.
3. **Model size.** The 7B model missed it when one side gave up. **Fix:** Qwen2.5-14B for every method. More consistent when the order is swapped: 0.93 vs 0.80.

**Q&A backup.**
- How "no stance" is handled at each level: at tweet level (E11), only stance tweets are scored; at stock-day level (E13/E15), the SPLIT scale defines "no one takes a side" as 0.
- FinBERT calls 76% of tweets neutral.
- 7B and 14B SPLIT correlate −0.25. 7B ignores a conceding side (SPLIT 0.53 vs 0.57; 14B: 0.17 vs 0.52).
- A 1–7 scale put 46–50% of answers on one value, and token probabilities were overconfident, so we use a 0–100 score in a fixed JSON format.
- In pilots the debate overturned the single call's direction on 17–24% of tweets (14B: 17%), while 3 independent samples at temperature 1 barely differed (49 of 50 tweets in the lowest spread bin).
- In 30 hand-checked 7B debates, 27% had an argument that misread a tweet or contradicted itself.

Sources: results summary §5.3–§5.7, §9.

## 9 · Debate costs 3.3× and is not more stable (p.8)

**On the slide.**
- **Cost per reading:** debate 4,621 tokens over 3 calls (bull case 1,493 + bear case 1,477 + judge 1,650) vs direct 1,382 tokens over 1 call → **3.3×**.
- **Stability**, explained on the slide (measure the same days twice from different random 30-tweet samples and correlate; 0 = unrelated, 1 = same ranking both times):
  - **equinxx, 2021–22, 100 days:**
    - debate, 1 sample, 3 calls: 0.63;
    - no debate, 3 samples, 3 calls: 0.66;
    - debate, 3 samples, 9 calls: 0.83.
    - Same number of calls → same stability; the debate pulls ahead only with three times the calls.
  - **Top Companies, 2015–19, 6,282 days:** debate 0.53 vs no debate **0.70**. No debate is more stable, at about a third of the cost.

**Q&A backup.**
- No debate with 1 sample on equinxx: 0.54.
- Top Companies breakdown (debate / no debate):

  | Measure | Debate | No debate |
  |---|---:|---:|
  | Within each stock | 0.30 | 0.43 |
  | As used in the regression (after removing each stock's level and the controls) | 0.24 | 0.33 |
  | TSLA only | 0.21 | 0.56 |
  | Same sample, two orders | 0.88 | 0.87 |

  The instability comes from which 30 tweets are drawn, not from argument order.
- The why-slide shows 0.52 / 0.79 because E16 used a 200-day subset.
- E14 rule (fixed in advance): the smallest number of samples m whose debate-SPLIT retest reaches 0.75 → v2 frozen with m = 3.

Sources: results summary §9 (E14), §11.1, §11.2.

## 10 · Why: the score hinges on whether one side gives up (p.9)

**On the slide.**
- **E16 — change only what the judge sees.** Same bull and bear cases; stability across two tweet samples; 200 Top Companies days.

  | What the judge sees | Stability |
  |---|---:|
  | Tweets + both cases | 0.52 |
  | Tweets + bull case only | 0.53 |
  | Tweets + bear case only | 0.55 |
  | Tweets only (no debate) | 0.79 |

  One side's case gives almost the same scores as both; any case makes the judge less stable than the tweets alone.
- **Error analysis — who gives up decides.**
  - The 20 days where debate and no debate differ most are all strongly bearish; the bull agent admits the tweets don't support it, so the judge calls it consensus. Example: TSLA 2018-04-17, SPLIT 5 (debate) vs 85 (no debate).
  - Across all 6,285 Top Companies days: the bull side gives up on **88%** of strongly bearish days, the bear side on **73%** of strongly bullish days; scores cluster at two levels.
- **Takeaway:** the debate adds a "did one side give up?" switch, not new information. That switch tracks how one-sided the sentiment is (SPLIT vs |LEAN|: r = −0.49 on equinxx, −0.41 on Top Companies) → RQ2 must control for sentiment.

**Q&A backup.**
- Cases only, no tweets: stability 0.58.
- One-side scores correlate 0.82–0.84 with the full debate.
- 17 of the 20 days are TSLA.
- 61% of debate scores fall in 5–20 and 22% in 60–75.
- No debate on equinxx: SPLIT vs |LEAN| r = −0.32.
- Asymmetry: on strongly bearish days (729), no debate rates them as more divided (0.59 vs 0.37); on strongly bullish days (733), 0.31 vs 0.10.

**Open (CHECK).** The error analysis was read by hand by Claude and has not been reviewed by a team member. Review the 20 days before presenting it.

Sources: results summary §11.3, §12.

## 11 · Against human labels, debate shows no edge (p.10)

**On the slide.**
- **Single tweets: bullish or bearish?** (E12, 100 tweets × 5 annotators):
  - overall direction accuracy: single call 95%, debate 94%, annotators 91–96% → both reach human level;
  - on the tweets where the two methods differ: annotators 75–93%, single call 73%, debate 42%;
  - head to head on the 15 tweets with opposite answers and a human majority: single call 11, debate 4, p = 0.63 → too few to call;
  - **conclusion:** debate is no more accurate than a single call; if anything, the single call does better.
- **Whole stock-days: how divided?** (H2c, 40 days × 3 raters, reading the same 30 tweets as the model):
  - ICC 0.35, below the pass line of 0.50 set in advance → no verdict;
  - not read, by that rule: debate looks closer on 15 of 20 contested days, but this changes when any one rater is dropped;
  - **conclusion:** people cannot agree on what SPLIT measures, so they cannot referee the methods.
- **Rules fixed before looking:** on shuffled labels the planned test flagged ~30% false positives, so we used a permutation test (4.5% on E12, 3.5% on H2c), then ran the real data once.
- **RQ1 takeaway:** day-level disagreement is hard to judge, for people and models alike.

**Q&A backup.**
- Accuracy is scored against the majority of the *other* annotators (the "human ceiling").
- The 73% / 42% figures are on the 40 tweets where the methods differ; they are descriptive, not a significance test.
- Head to head: sign test p = 0.118, permutation p = 0.632. Without TSLA: 3 vs 4, p = 1.000. Leaving out any one annotator: p 0.39–0.75.
- Why the permutation test: humans call most tweets bullish, so a method that also leans bullish "wins" by default; the permutation test removes that advantage.
- Annotator agreement: Fleiss κ 0.34; 91 of 100 tweets have ≥ 3 of 5 agreeing; 30 unanimous.
- Model vs human tweet-level disagreement: Spearman 0.24 for both methods.
- H2c details: single rater ICC(2,1) 0.15, ICC(2,3) 0.35; pairwise rank correlations between raters 0.35, 0.22, −0.05. Without TSLA only 3 contested days remain.
- Sheets showed only tweets (no model scores); everyone worked alone, without AI tools.

Sources: results summary §14; `code/analysis/results/rq1.txt`; prespec `project/topic/2026-11-09-rq1-annotation-prespec.md`.

## 12 · The bar to beat: market data explain half (p.11)

**On the slide.**
- R² explained (0 = explains nothing, 1 = predicts it perfectly).
- **Market-only forecast** (equinxx 2021–22; fit on the first 70% of days, scored on the last 30%):

  | Model | Test R² |
  |---|---:|
  | today's volatility + each stock's usual level | 0.429 |
  | + VIX + tweet count | 0.438 |
  | + last week's and month's volatility | **0.495** |

  Any tweet measure has to add something on top of 0.495.
- **Classic NLP baseline — FinBERT disagreement adds nothing.** Added to the "+ VIX + tweet count" level: R² 0.438 → 0.449, but its weight is negative (more disagreement → calmer days, against theory) and not significant. FinBERT labels 76% of tweets neutral.
- **Takeaway:** the bar is high, and classic NLP can't clear it. Can the LLM's SPLIT? → next slide.

**Q&A backup.**
- Train / test split: 662 / 194 stock-days, cut at 2022-06-14. Training R² of the three models: 0.492 / 0.544 / 0.562.
- The "R² ≈ 0.54" quoted at the Oct 14 TA meeting was a training R².
- FinBERT was tested against 0.438 because that was the baseline at the time; it does not beat 0.495 either.
- On Top Companies the full set of controls reaches 0.548 out of sample (see slide 13).

Sources: results summary §5.1, §5.2, §10.

## 13 · The "signal" disappears once sentiment is controlled (p.12)

**On the slide.**
- t explained (how far disagreement's effect is from zero; above 1.96 = significant, p < .05).
- **Each pair is the same regression run twice; only the sentiment term changes.**

  | Group | What is measured | Sentiment left out | Sentiment included |
  |---|---|---:|---:|
  | E11 · tweet-level index, equinxx | each tweet bull or bear, then one score per day | 2.10 | 0.70 |
  | E13 · SPLIT, equinxx | the judge rates how divided the whole day is | 1.97 | 1.08 |
  | E15 · SPLIT, Top Companies | same test on new data, fixed in advance | 4.18 | 1.86 |

- **E15 · pre-registered · Top Companies:**
  - t = 1.86 → not significant after correcting for testing several measures (p = 0.13);
  - forecast on unseen days: no gain, R² 0.548 → 0.549;
  - without TSLA: t = 1.19;
  - debate vs no debate: no extra information (p = 0.24).
- **RQ2 answer: no.** With sentiment in the model, disagreement does not predict tomorrow's volatility (two datasets, one pre-registered). The crowd is 92.5% bullish, so "disagreement" mostly means that bearish voices appeared that day.

**How to read 4.18.** It is what one would wrongly report by leaving sentiment out. The E15 bar is tallest because t grows with sample size (6,285 days vs ~850–1,250 on equinxx), not because the effect is larger. With that much data, a non-significant result after the sentiment control is a well-powered null.

**Q&A backup.**
- **Controls by experiment:** E11 controls net bullishness B, with the index = Antweiler–Frank √(1 − B²) and B = (bullish − bearish) / (bullish + bearish). E13 controls LEAN; E15 controls LEAN and |LEAN|.
- **E11 without sentiment control:** single call and 3 personas passed Holm correction (t 2.53 / 2.62, Holm p 0.035), the debate did not (t 2.10, Holm p 0.071). With the control they fall to t 1.70 / 1.72, also below 1.96. Debate adds nothing beyond the single call (t 0.24); the two agree on direction for 96.6% of stance tweets.
- **E13:** t 1.08, p 0.28 (without TSLA 0.60); debate beyond no debate t 1.08, p 0.28.
- **E15 exact numbers:**
  - Holm p 0.127;
  - out-of-sample R² 0.5483 → 0.5485 (rolling monthly, 5,030 days);
  - debate beyond no debate t 1.55, Holm p 0.243;
  - v2 measure t 0.35, Holm p 0.729;
  - smallest effect detectable with 80% power ≈ ΔR² 0.001.
- **E15 robustness (v1 t):** level instead of abnormal 2.55; day fixed effects 1.37; without earnings days 1.90; 2015–17 0.55; 2018–19 1.87; by stock AAPL −0.41, AMZN 2.52, GOOGL 1.59, MSFT −0.47, TSLA 1.56; bots removed 1.36 → 1.31.
- **Why sentiment explains it:** 92.5% of 14B stance tweets are bullish, and 71% of equinxx stock-days have only one direction.

Sources: results summary §7, §8, §10.

## 14 · Even a perfect measurement would add at most 0.9% (p.13)

**Purpose.** Answer the TA's question: could noise in our readings be hiding a real effect?

**On the slide.**
- ΔR² explained (the extra share of tomorrow's volatility that disagreement explains; Top Companies, E15).

  | Bar | Value | Meaning |
  |---|---:|---|
  | Our upper bound | 0.88% | real data, noise removed, worst case |
  | Pure chance | 0.95% | same calculation on shuffled data, where there is no effect by construction |
  | What the VIX adds | 1.16% | one ordinary market variable, for scale |

  Our bound is no higher than pure chance, and smaller than what the VIX alone adds.
- **How the bound is built:**
  1. observed: disagreement adds 0.03% (ΔR² 0.00027);
  2. readings are noisy: reliability 0.13;
  3. undo the noise: observed ÷ reliability;
  4. worst case: one-sided 95% upper bound over 2,000 trading-day block-bootstrap resamples.
- A planned follow-up, reading every tweet of the day, was dropped: no hint of signal (permutation p = 0.12).
- **Takeaway:** noise is not the reason. Even a perfect measure would add under 1%, no more than chance.

**Q&A backup.**
- Reliability 0.13 is after removing all controls including sentiment (0.116 on days with ≥ 300 tweets). The 0.24 on slide 9 is before removing sentiment.
- Corrected ΔR²: 0.0021 (real) vs 0.0018 (shuffled).
- Secondary bounds:
  - no debate v1: 0.0045; no debate v2: 0.0010;
  - debate v2 and E11 debate: not identifiable;
  - E11 single call: 0.037 (very wide).
- Reading more tweets per day could raise the observable ΔR² to at most 0.12% (1 sample), 0.27% (3 samples), 0.58% (≈ all tweets).
- Log tweet count adds ΔR² 0.00014.
- The method and the follow-up rule were fixed in advance, with two amendments agreed before the real run.

Sources: results summary §13; prespec `project/topic/2026-10-28-upper-bound-prespec.md`.

## 15 · Takeaways, limitations and next steps (p.14)

**On the slide.**
1. **RQ1 · Measurement: no.** Debate shows no edge against human labels, is not more stable, and costs 3.3×; one side's case does as well.
2. **RQ2 · Prediction: no.** No signal beyond sentiment on two datasets; even a perfect measure would add under 1%.
3. **The concept.** Day-level disagreement is hard to judge, for people too (ICC 0.35).
- **Our contribution:** the first test of debate as a way to *measure* disagreement, with a pre-registered confirmation and a noise-corrected bound: a clear negative result.
- **Limitation → next step:**

  | Limitation | Next step |
  |---|---|
  | One-round debate: each side writes its case alone, no rebuttal | Multi-round debate, where each side answers the other |
  | Bullish crowd (92.5%): disagreement ≈ sentiment | Test where views are more balanced (other forums, sell-offs) |
  | Narrow setup: one 4-bit model family (Qwen2.5-14B); TSLA-heavy equinxx | Larger models, other model families, more stocks |
  | Small human studies (100 tweets, 40 days); people disagree on whole days | Define day-level disagreement people agree on; larger study |

**Open (TO DECIDE).** The next steps are placeholders drawn from the limitations; replace them with the team's own choices. Final report due Dec 15, 6:30 PM.

Sources: results summary §1, §15; midterm report §2.

---

## Open items before 11/18, 4:00 PM

| # | Item | Slide |
|---:|---|---|
| 1 | Keep or change "Price" in the registered title | 1 |
| 2 | Find the source for "LLMs reach about 50–53%" on next-day direction | 2 |
| 3 | Confirm Cheng, Hu & Li's target (volume or returns) | 2 |
| 4 | A team member reviews the 20 error-analysis days | 10 |
| 5 | Team chooses the next steps | 15 |
| 6 | Team rewrites all slide wording in its own words (or cites AI use with prompts, per the course policy) | all |
| 7 | Decide presenters (2–3 max) and who covers which slides | — |
| 8 | Trim speech to fit 5 min; rehearse with a timer | — |
| 9 | Put the deck into the shared deck once its link is posted | — |
