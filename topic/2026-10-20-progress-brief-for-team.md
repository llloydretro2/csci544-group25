# Group 25 — Progress Brief for the Midterm Report (as of Oct 20)

*From Haosen. This is background for whoever writes each report section: what was done, how, what came out, and how to read it. It is not report text — please write in your own words. Numbers are exact; the file paths at the end let you check any of them.*

---

## 0. Status at a glance

| Area | Status |
|---|---|
| Data cleaning + data-quality findings | ✅ done |
| Volatility baseline on unseen days | ✅ done |
| FinBERT (traditional baseline) | ✅ done |
| Debate pipeline + comparison arms (single call, personas) | ✅ built and piloted |
| Measurement checks: reliability, position bias, model size (7B vs 14B), argument quality | ✅ done (14B argument audit still to do) |
| First full run (24,421 tweets, 7B and 14B) | ✅ run |
| **First main test** | ⚠️ **done but VOIDED** — it measured the wrong kind of disagreement (§6.8–6.10) |
| **Redesigned main test** | ❌ next step, design fixed in advance (§7) |
| **Human labels (RQ1)** | ❌ sheet ready, needs ≥ 3 of us (~15 min each) |
| Upper bound, context ablation | ❌ planned for the final report |

**One-sentence summary:** the data, baseline and debate pipeline work, and the measurement checks look good; our first main test found no link to volatility, and diagnosing why showed that our disagreement measure captured how *ambiguous each tweet* is rather than how much *investors disagree with each other*, so we redesigned the main test before running it again.

---

## 1. The project in plain words (Report §1)

- **Question.** When people disagree about a stock on social media, does that predict how much its price will swing the next day (volatility)? And can a *debate* between two AI agents measure that disagreement better than simply asking an AI once?
- **Why volatility, not price.** Tweet sentiment is a weak predictor of whether a price goes up or down. Finance research links investor *disagreement* to volatility and trading volume. Volatility is also risk, so it is useful even when direction is unpredictable.
- **Research questions.**
  - **RQ1 (measurement):** Does an interactive bull/bear debate measure disagreement better than independent sampling (one call, repeated samples, investor personas)? Ground truth: how much human annotators disagree.
  - **RQ2 (prediction):** Does debate-measured disagreement predict next-day volatility beyond past volatility and the VIX?
- **Change since the proposal.** The main target moved from **price** to **volatility**, after the TA feedback on Oct 1 and the TA meeting on Oct 14. Price direction stays as a possible secondary outcome. Our working title still says "Price and Volatility".

---

## 2. Data (Report §3)

**Source.** The public "stock tweets for sentiment analysis and prediction" dataset (Kaggle, by equinxx; we use the identical HuggingFace mirror): **80,793 tweets, 25 tickers, 2021-09-30 to 2022-09-29**. Prices from Yahoo Finance via `yfinance`: the 6 stocks + SPY + VIX, 2021-08-02 to 2022-10-28.

**Cleaning pipeline** (`project/code/clean_equinxx.py`):

| Step | Tweets left |
|---|---:|
| Raw | 80,793 |
| Keep 6 usable tickers (TSLA, AAPL, AMZN, NIO, META, AMD) | 54,566 |
| Drop exact duplicates within a ticker | 54,387 |
| Keep tweets that actually mention the company (cashtag or name) | 53,449 |
| Drop near-duplicates within a stock-day | **53,356 kept** |

- Text repair (garbled characters, HTML entities) was needed in 45.4% of tweets.
- Each tweet is assigned to the **first market close after it was posted** (4 PM ET; after-hours and weekend tweets count for the next trading day). So everything known "on day t" was posted before day t's close.
- **Analysis universe:** stock-days with **≥ 10 kept tweets → 856 stock-days**.

| Ticker | Kept tweets | Stock-days ≥ 10 tweets | Median tweets/day |
|---|---:|---:|---:|
| TSLA | 37,136 | 253 | 114 |
| AAPL | 4,717 | 186 | 14 |
| AMZN | 3,677 | 133 | 10 |
| NIO | 2,885 | 114 | 9 |
| META | 2,746 | 89 | 7 |
| AMD | 2,195 | 81 | 7 |

**Data-quality findings (not reported by previous users of this dataset, worth a paragraph):**
- **PG and MSFT tweets are copies of AMZN's:** the three tickers have 4,080 identical tweets each; 90% of "PG" tweets mention Amazon, only 0.7% mention Procter & Gamble.
- **"TSM" is almost entirely an esports team:** only 2.0% of 10,995 TSM tweets mention $TSM, TSMC or the chip maker.
- **F (Ford)** has 31 tweets, about 7% about Ford.
- 6,948 tweet texts appear under more than one ticker.
→ That's why we keep only 6 tickers and only tweets that mention the company. Note that TSLA dominates (about 30% of stock-days and most tweets).

**Volatility.** Daily Parkinson estimator from the day's high and low: σ = √( (ln(High/Low))² / (4 ln 2) ). Target = log σ on the **next** trading day.

**Train / test split.** The first 70% of trading days are for fitting and the last 30% are held out: **train 662, test 194 stock-days** (cut at 2022-06-14). The test days are never used for fitting.

---

## 3. Method (Report §4)

### 3.1 Per-tweet scoring (all prompts use the same open-source model, run locally, no paid APIs)

1. **Stance check:** "Is the author saying, or clearly implying, that the stock will go up or go down? yes / no". We added this after finding that most tweets take no stance (see §6.3).
2. **Single call:** "How likely is it that the author is bullish on the stock rather than bearish? 0–100". This gives c, the probability that the author is bullish.
3. **Debate:**
   - **Bull agent:** the strongest case, in at most 3 sentences, that the author is bullish, using only what the tweet says.
   - **Bear agent:** the same for bearish.
   - **Judge:** reads the tweet and both arguments and gives c (0–100). It is asked twice, with the two arguments in both orders, and the two answers are averaged (this removes a position bias; §6.4).
4. **Comparison arms at the same call budget** (3 calls, like bull + bear + judge):
   - **Independent sampling:** the same question 3 times at temperature 1.
   - **3 investor personas** (system prompts: a retail day trader, a long-term fundamental investor, a cautious bank risk analyst), each asked once. This is how prior work measures disagreement (*The Market's Mirror*; Wang & Zhang).
   - **FinBERT** (traditional NLP baseline, no LLM): positive / negative / neutral probabilities; c = P(pos) / (P(pos) + P(neg)).

### 3.2 From c to disagreement
- Per-tweet "how split" score: **d = 1 − |2c − 1|**. Examples: c = 0.5 → d = 1 (evenly split); c = 0.95 → d = 0.1; c = 0.75 → d = 0.5.
- Daily aggregation: see §6.8 (first version, voided) and §7 (redesigned version).

### 3.3 Models and compute
- Qwen2.5-7B-Instruct and Qwen2.5-14B-Instruct (open-source, Apache-2.0).
- Pilot v1 ran on USC's CARC cluster (A40 GPU, bf16). The CARC GPU queue was very slow (900+ jobs pending, ~420 ahead of us), so later runs used Haosen's RTX 4070 Ti (12 GB) with Ollama: **7B at 8-bit (near full precision), 14B at 4-bit**. An early 200-tweet pilot ran on a MacBook (4-bit 7B, MLX).
- Settings: greedy decoding (temperature 0) except the sampling arm; fixed seed; context length 2048 (the longest prompt was 560 tokens).

---

## 4. Experimental design (Report §5)

| Experiment | Hypothesis | Ground truth (Y) | Prediction (Ŷ) | Metric |
|---|---|---|---|---|
| **RQ1: measurement validity** | The debate's judgment tracks human judgment better than the other arms | Human annotators' stance labels and how much they disagree | Each arm's c / d | Agreement / Spearman ρ; Fleiss' κ among annotators as the ceiling |
| **RQ2: volatility prediction** | Adding debate-measured disagreement lowers prediction error beyond the baseline, and beyond the other arms | Next-day log volatility | Regression: past volatility + weekly/monthly volatility + VIX + tweet count + ticker effects (+ disagreement) | R² and MSE on the 194 held-out stock-days; 95% CI from a day-block bootstrap |
| Upper bound | Human-measured disagreement shows the most any measure could add | Same as RQ2 | Same regression with human disagreement | Share of that ceiling the debate recovers |
| Robustness | Results hold across subsets and outcomes | — | — | Stance-rich days, without TSLA, volume as the target |

---

## 5. Baseline results (Report §6)

Held-out R² for next-day log volatility (856 stock-days in the universe; 194 test):

| Model | R² train | **R² test** |
|---|---:|---:|
| B0: ticker effects + today's volatility | 0.492 | 0.429 |
| B1: + VIX + tweet count | 0.544 | **0.438** |
| B2: + weekly and monthly volatility (HAR terms) | 0.562 | **0.495** |

- **The bar is high:** market information alone explains about half of tomorrow's volatility on unseen days. B2 is our main baseline.
- The "R² ≈ 0.54" we quoted at the Oct 14 TA meeting is B1's *training* R²; on held-out days it is 0.438.

---

## 6. Experiments and results so far (Report §6)

### 6.1 FinBERT disagreement (traditional baseline)
- **Setup:** FinBERT (`ProsusAI/finbert`) scored all 49,923 kept tweets on the 856 stock-days. Labels: 10.4% positive, 13.3% negative, **76.3% neutral**. Several daily disagreement versions were added to B1 and B2.
- **Result:** no meaningful gain. The best version (only non-neutral tweets) moves B2's test R² from 0.495 to 0.503, but its coefficient is **negative** (more disagreement → lower volatility), the opposite of theory. We compared many versions, so this is most likely chance.
- **Reading:** a standard sentiment model's disagreement adds nothing. This is the bar the debate has to beat.

### 6.2 Debate pilots: is the debate's score usable at all?
| Run | Tweets | Model | Debate overturns the single call's side | Debate vs single call (Spearman) |
|---|---:|---|---:|---:|
| v1 (CARC, Oct 14) | 50 | 7B bf16 | 24% | 0.48 |
| v2 (Mac) | 200 | 7B 4-bit | 26% | 0.50 |
| v2 (4070 Ti) | 500 | 7B 8-bit | 24% | 0.40 |
| v2 (4070 Ti) | 500 | 14B 4-bit | 17% | 0.62 |

- The debate's scores spread over the whole 0–1 range (the main early risk was that every tweet gets the same score). The debate also measures something different from a single call.
- **Independent sampling and personas barely disagree:**
  - v1: 3 samples at temperature 1 were nearly identical (49 of 50 tweets in the lowest spread bin).
  - The 3 personas disagree on the direction for only 6% (Mac 7B), 14% (7B) and 3% (14B) of tweets. One model playing several personas mostly gives the same answer.
- Dropped ideas: a 1–7 rating scale (answers bunched even more: 46–50% on one value); reading token probabilities (overconfident: 46 of 50 tweets near 0 or 1).

### 6.3 Most tweets take no stance
- Share of tweets the model says take a stance: 19% (Mac 7B), **13% (7B)**, **23% (14B)**.
- Why it matters: a tweet with no stance gets c ≈ 0.5, so it would count as *maximally contested* when it is really *empty*. FinBERT has the same problem: 76% of tweets are neutral and get c ≈ 0.5. So we score disagreement only on stance tweets.

### 6.4 Reliability: does the judge's score change if the two arguments swap order?
| Model | Rank correlation, original vs swapped order | Tweets that change side | Mean c, bull first → bear first |
|---|---:|---:|---|
| 7B 4-bit (Mac, 200) | 0.81 (0.88 on stance tweets) | 5% | 0.676 → 0.605 |
| 7B 8-bit (500) | 0.80 | 8% | 0.673 → 0.645 |
| **14B 4-bit (500)** | **0.93** | 10% | 0.615 → 0.578 |

- Scores are mostly driven by the tweet, not by noise.
- There is a **position bias**: the judge leans toward whichever argument it reads first (by up to ~0.07 in c). The fix is to ask in both orders and average.

### 6.5 Model size: 7B vs 14B (same 500 tweets)
- 14B is the better measuring tool: more stable (0.93 vs 0.80), less bunching (the most common judge value takes 20% of answers vs 40%), and it finds more stance tweets (23% vs 13%).
- **Interesting:** the bigger model's debate is *closer* to its single call (17% overturned vs 24%). On stance tweets the 14B debate even makes the judge *more* decisive (mean d 0.22 vs 0.25 for a single call). So part of the 7B debate's "difference" may be small-model instability rather than real information from the debate.
- Speed on the 4070 Ti: 500 tweets × 11 calls took 12.9 min (7B) and 18.0 min (14B).

### 6.6 Argument quality (7B, 30 debates audited by hand)
- 8 of 30 (27%) had at least one argument that misread the tweet (4) or contradicted itself (4). Example: a tweet comparing NIO's $1.5B revenue with RIVN's $1M, where the bear argument said "NIO has significantly lower revenue".
- 7 of 30: one side refused to argue ("this tweet does not show the author is bearish"). That is itself a sign the tweet is one-sided.
- 11 of 30 judge scores were exactly 0.85.
- The 14B audit is still to do.

### 6.7 Small pre-check against volatility (training days only)
- **Setup:** 30 stock-days where tomorrow's volatility was much higher than the baseline predicted vs 30 where it was much lower (5 + 5 per ticker); 406 tweets (6–8 per day); 4-bit 7B on the Mac.
- **Result:** using all tweets, no method separates the two groups. On stance tweets, the debate's disagreement is a bit higher before surprises (0.41 vs 0.30; rank-biserial r = 0.28, p = 0.16, 35 days), while single calls and FinBERT show no gap. The gap shrank as we added data (r: 0.37 → 0.33 → 0.28). **Reading: no clear link.**

### 6.8 First full run and first main test — VOIDED (please report it as such)
- **Run:** 24,421 tweets (up to 50 per stock-day, all 856 stock-days). Stance check and single call on every tweet; personas and debate on stance tweets. 14B: 5,386 stance tweets (22%), 86,544 calls, about 4 h. 7B: 3,233 stance tweets (13%), 71,473 calls, about 2 h.
- **First-version measure:** for each stock-day, **the average of d over its stance tweets**, i.e. how contested each individual tweet is, averaged.
- **Result:** on the 194 held-out stock-days, **no disagreement measure improved on B2** (test R² 0.495), for either model. That includes debate, single call, personas, persona spread, across-tweet disagreement and the version without the stance filter.
  - 14B debate: test R² 0.488, ΔMSE −0.0016, 95% CI [−0.0035, 0.0002].
  - On training days there is a weak relationship in the expected direction (14B debate coefficient t ≈ 1.6–1.8; 7B single call / personas t ≈ 2.3–2.9), but it doesn't carry over to the later days, and the debate is not stronger than a single call.
- **Robustness:** the same on days with ≥ 5 or ≥ 8 stance tweets, and without TSLA.
- **Volume as the target** (next-day log volume; baseline test R² 0.577): no significant gain. The best was the 14B debate (t = 1.7, test R² +0.004, CI includes zero).

### 6.9 Diagnosis: why the first main test is voided
- **The measure didn't match the concept.** In finance, "disagreement" means *different investors hold different views*. Our first measure averaged *how ambiguous each tweet is*. These can be opposites:

| One day's 4 tweets | c per tweet | d per tweet | First-version D | Investors' actual disagreement |
|---|---|---|---:|---:|
| 2 strongly bullish + 2 strongly bearish | 0.95, 0.95, 0.05, 0.05 | 0.1 each | **0.1 (low)** | **maximal** |
| 4 ambiguous ("earnings great, but valuation is insane") | ≈ 0.5 each | ≈ 1 each | **≈ 1 (high)** | **small** |

  The debate, by design, finds both sides of *each* tweet, so it amplifies per-tweet ambiguity.
- **Evidence:** the first-version D barely correlates even with *today's* market activity (14B debate: ρ = −0.04 with today's volatility, 0.12 with today's volume). If it can't track today, it can't forecast tomorrow.
- **Ruled out:** "the information is already priced in today", since D isn't correlated with today's volatility.
- **Secondary issue:** the correct, across-tweet measure needs many stance tweets per day, but we had only 3–4 on a median day (14B: median 4). With 4 tweets the measure can only take a few values (0, ≈ 0.87, 1).
- **Side finding:** the *share of tweets that take a stance* does track today's volatility (ρ = 0.36): people take sides on volatile days.
- **Honest note:** the per-tweet-average definition was part of our plan from Oct 14 and wasn't caught before the run.

### 6.10 What stays valid from the first run
- All tweet-level scores (stance, single call, personas, both judges) are kept and reused.
- The baseline, FinBERT, pilots, reliability, model-size and audit results above are unaffected.

---

## 7. Redesigned main test (next step; fixed in advance)

To avoid "trying until something works", we write the main test down **before** running it, run **only this one** as primary, and report the first version and its diagnosis openly. We also say in the report that the test period has already been looked at once.

| | First version (voided) | Redesign |
|---|---|---|
| **Primary measure** | Average of per-tweet ambiguity | **Disagreement between tweets:** each stance tweet is called bullish (c > 0.5) or bearish (c < 0.5) by the debate's judge; daily D = √(1 − B²), with B = (bullish − bearish) / (bullish + bearish) (Antweiler & Frank 2004) |
| Role of the debate | Produce the disagreement score directly | **Read each tweet's stance more accurately** |
| Tweets | Up to 50 per stock-day (24,421) | **All kept tweets on the 856 stock-days (≈ 49,900)**; the 24,421 already scored are reused |
| Comparison | Single call, personas, FinBERT | Same; each arm uses its own stance calls in the same formula |
| Evaluation | Train/test split, B2 baseline | **Unchanged** |
| Model | 14B and 7B | **14B only** (7B kept for the model-size comparison) |
| Secondary | — | The first-version measure; volume as the target |

- **Cost:** ~25,500 more tweets. Stance + single call ≈ 70 min on 14B; debate on the new stance tweets (≈ 5,000) ≈ 2.5–3 h. Timing to be decided.
- **Link to RQ1:** the human labels (bullish / bearish / no view) directly test whether the debate reads stance better than a single call. That is exactly what the redesigned measure relies on.

---

## 8. Not done yet

1. **Human labels (RQ1).** 60 tweets, bullish / bearish / no view, ≥ 3 people labelling independently, ~15 min each. The sheet and scoring script are ready. This is the most likely place for a positive result, and the key to interpreting a null.
2. **Redesigned main test** (§7).
3. **14B argument-quality audit** (30 debates).
4. **Upper bound** (needs labels covering whole stock-days): plan only for the midterm report.
5. **Context ablation** (Mario's direction): scope to be decided, e.g. tweet only vs. + past week's sentiment.
6. Other robustness: per-ticker results, price direction as a secondary outcome.

---

## 9. Limitations to state

- One year of data, 6 tickers, TSLA-heavy; test period is 194 stock-days (Jun–Sep 2022), so small effects are hard to detect.
- Few stance tweets per day (median 3–4 in the first run).
- Quantized models (8-bit 7B, 4-bit 14B); a full-precision check is queued on CARC.
- 7B arguments are noisy (27% flawed in the audit); judge scores bunch at 0.85 (less so for 14B).
- The test period has already been looked at once (first main test), which we disclose.
- The stance-check prompt wording was chosen on 6 tweets and still needs human validation.

---

## 10. Milestones (Report §7)
- **Proposal milestones:** the two original milestones are in Mike's proposal text. Please paste them and note progress.
- **Why the plan changed:** TA feedback (Oct 1: related work and novelty; Oct 14: be explicit about Y / Ŷ / baseline / metric, the link between agent output and the target, and an upper bound).
- **Updated milestones** (dates to agree): redesigned main test; human labels (60 → ~300 tweets × 3 annotators); upper bound; robustness + context ablation; final presentation Nov 19 – Dec 3; final report Dec 15.

---

## 11. Numbers cheat sheet

| Item | Value |
|---|---|
| Raw tweets / tickers / period | 80,793 / 25 / 2021-09-30 – 2022-09-29 |
| Kept tweets (6 tickers) | 53,356 |
| Stock-days with ≥ 10 tweets | 856 (train 662, test 194) |
| Baseline B1 / B2 held-out R² | 0.438 / 0.495 |
| FinBERT neutral share | 76.3% |
| Debate overturns single call | 24% (7B) / 17% (14B) |
| Judge order-swap rank correlation | 0.80 (7B) / 0.93 (14B) |
| Stance tweets | 13% (7B) / 23% (14B) on 500; 22% (14B) on the full run |
| Personas disagree on direction | 14% (7B) / 3% (14B) of tweets |
| 7B arguments with a flaw | 27% (8 / 30) |
| First full run | 24,421 tweets; 14B 86,544 calls ≈ 4 h; 7B 71,473 calls ≈ 2 h |
| First main test | no gain on held-out days (VOIDED) |

---

## 12. Glossary

- **Volatility:** how much a price swings in a day (here, from the day's high and low).
- **VIX:** the market's "fear index", i.e. expected market-wide volatility.
- **Held-out / unseen days:** the last 30% of trading days, never used for fitting.
- **R²:** share of variation in next-day volatility the model explains on those days.
- **ΔMSE:** how much prediction error drops when a feature is added (positive = helps).
- **Stance tweet:** a tweet that says or clearly implies the stock will go up or down.
- **Arms:** the methods we compare (single call, sampling, personas, debate, FinBERT).
- **Position bias:** the judge favours the argument it reads first.
- **Antweiler & Frank index:** √(1 − B²), the disagreement between bullish and bearish messages on a day.

---

## 13. Where things are (repo paths)

- Data cleaning: `project/code/clean_equinxx.py`; output in `project/data/processed/`
- Baseline, FinBERT, first main test: `project/code/analysis/` (results in `results/`; see `results/README.md` for which files are from the voided first version)
- Pilots, full run, validity checks: `project/code/carc/` (results in `results/<date>-…/summary.txt`)
- Human-label sheet: `project/annotation/2026-10-19-mini60/`
- Redesign discussion: `project/topic/2026-10-20-main-experiment-redesign.md`

**AI-use note:** much of the analysis code and these notes were produced with an AI assistant (Claude). Course policy requires citing AI use, with prompts, where it is allowed. Let's confirm the project's policy and add an AI-use statement to the report.
