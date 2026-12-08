# Group 25 Final Report

**[GUIDE] Delete every paragraph that starts with [GUIDE] before submitting.** They say what each section must answer, how long it should be, and which numbers to use. Write the report text yourselves: the GUIDE text was drafted with an AI assistant and must not be copied into the report (course policy: AI-generated content must be cited with the prompts used). The numbers in the tables come from our own result files and can be used as they are.

**[GUIDE] Due Dec 15, 2026, 6:30 PM, Brightspace, no late days. ACL format, 10pt, single-spaced, 8 pages of main text (sections 1–9); references and the appendix may add up to 15 pages. Every experiment that the main text does not use goes in Appendix A (Additional Experiments and Ablations).**

[GUIDE] How to read the GUIDE notes below. Every experiment is described as Data, Setup, Procedure, Results and Meaning, with the source file in parentheses. Paths are relative to `project/`; "results/" means `project/code/analysis/results/` and "carc/" means `project/code/carc/`. Experiment codes (D1, E15, X3, …) refer to the cards in `presentations/final/experiment-cards-qa.md`; do not put the codes in the report. Main text: D1, D2, P1, E11, E13, E15, M2, the E15 rerun without TSLA, E12, E14, H2c, M1, X3, E17 and the "what the debate changes" analysis. Everything else is in Appendix A. The facts are far more than 8 pages can hold: choose what to say, keep the exact numbers when you do.

**Working title:** [team to decide — the midterm title mentions price prediction, which we no longer do]

## Abstract

[GUIDE] 150–200 words, written last. Problem in one sentence; method in two (an LLM judge reads 30 tweets per stock-day and rates disagreement SPLIT and sentiment LEAN, with or without a bull–bear debate, on two datasets); one result with one number for each research question; a one-sentence takeaway.

[GUIDE] Candidate numbers (pick one per RQ): RQ2, replication on 6,285 Top Companies stock-days, debate SPLIT Holm p 0.127 (v1) and 0.729 (v2), out-of-sample R² 0.5483 → 0.5485; even with sampling noise removed, at most ΔR² 0.0088 versus 0.0116 for VIX. RQ1, stability across independent tweet samples, debate 0.83 vs direct 0.66 on equinxx (3 vs 3 samples) but 0.53 vs 0.70 on Top Companies (1 vs 1); debate costs about 3.3 times the tokens; human raters agreed too poorly (ICC(2,3) 0.35) to decide which is closer to humans.

## 1 Introduction

[GUIDE] 0.75 page. Midterm feedback: "The intro is one dense block so split motivation and research questions and method." Use three paragraphs with these subheadings.

### 1.1 Motivation

[GUIDE] Why disagreement among investors should matter for volatility (different beliefs lead to trading and price swings; Antweiler & Frank 2004). Why social media (cheap, real-time, large). Why LLMs (they read context that word lists and tweet-by-tweet classifiers miss). Who cares: anyone forecasting risk, and anyone using LLMs as measurement tools.

[GUIDE] Facts you can use to motivate the measurement problem: in our first dataset most tweets take no side (FinBERT labels 76.3% of 49,923 tweets neutral; the LLM stance check finds a side in 23%), and among tweets that do take a side 92.5% are bullish, so counting bulls and bears gives a disagreement index of exactly 0 on 71.3% of days (Section 6.2, Appendix A.2, A.5).

### 1.2 Research Questions

[GUIDE] One sentence each.

RQ1 (measurement): Does a bull–bear debate followed by a judge measure day-level disagreement better than asking the model directly, that is, more reproducibly across tweet samples and closer to human judgment?

RQ2 (prediction): Does LLM-measured disagreement predict next-day stock volatility beyond past volatility, market volatility (VIX) and sentiment?

### 1.3 Approach and Findings

[GUIDE] Two or three sentences: the pipeline, then the answers (RQ1: it depends on the dataset, and the debate costs about 3.3 times the tokens; RQ2: no, the apparent signal is sentiment). Mention that the main tests were pre-registered and replicated on a second dataset.

[GUIDE] Exact wording of the claims you can make: (1) three separate experiments (tweet-level E11, day-level on equinxx E13, replication on Top Companies E15) all show a disagreement "signal" that disappears once sentiment is controlled (E15: t 4.18 without the sentiment controls, Holm p 0.127 with them); (2) the replication was confirmatory: prompts frozen by hash before the run, analysis written before the data were read, real data analysed once; (3) on equinxx the debate is more stable (0.83 vs 0.66 with three samples each), on Top Companies the direct question is more stable (0.70 vs 0.53, and 0.89 vs 0.71 with three samples each) and 3.3 times cheaper.

## 2 Related Work

[GUIDE] 0.75 page. Four short groups, each ending with how we differ. Name and cite every paper.
- Social-media sentiment and markets: Bollen et al. 2011 (Twitter mood and Dow direction), Ranco et al. 2015, Oliveira et al. 2017. They predict index direction or returns; we predict firm-level next-day volatility and control for sentiment.
- Disagreement and volatility: Antweiler & Frank 2004 (message-board disagreement index), Checkley et al. 2017. They count bullish and bearish posts; few tweets take a side, so the count is near zero on most days (Section 6.2); we have a judge read the whole day.
- LLM agents and debate in finance: Market's Mirror 2025 (investor personas, stance detection), Ma et al. 2025 (multi-agent debate). We use debate as a measurement tool and test whether it beats one direct call.
- LLM-as-judge reliability: position bias (Zheng et al. 2023, MT-Bench) and self-critique prompting. We test order effects and self-critique in one prompt.

End with one sentence on what is new: a pre-registered, two-dataset test of whether LLM debate measures investor disagreement, and whether that disagreement adds anything beyond sentiment.

[GUIDE] Our own baselines that tie to this section: the Antweiler–Frank index AF = √(1 − B²) with B = (bullish − bearish)/(bullish + bearish) is our tweet-level measure (E11); FinBERT (ProsusAI/finbert) is the non-LLM baseline (Appendix A.1); the persona arm (retail day trader, long-term fundamental investor, cautious bank risk analyst) mirrors persona-based work; the MT-Bench swap test is Appendix A.12.

## 3 Data

[GUIDE] 0.5 page. One paragraph per dataset, then the shared cleaning rules. Both datasets download freely without an account.

| | equinxx (primary) | Top Companies (replication) |
|---|---|---|
| Source | Kaggle, stock-tweets-for-sentiment-analysis-and-prediction (CC0) | Kaggle, Tweets about the Top Companies from 2015 to 2020 (Metin et al. 2020, CC0) |
| Period | 2021-09-30 to 2022-09-29 | 2015-01-05 to 2019-12-31 |
| Stocks | TSLA, AAPL, AMZN, NIO, META, AMD | AAPL, AMZN, GOOGL, MSFT, TSLA |
| Tweets | 80,793 raw, 53,356 kept | 4,288,706 tweet–company rows, 3,451,102 kept |
| Stock-days | 856 with at least 10 tweets; 1,249 with at least 5 | 6,285 |
| TSLA share | about 30% of stock-days | 20% of stock-days |

[GUIDE] Cleaning (same rules on both): drop exact duplicates within a stock; fix encoding; keep tweets that mention the company; assign each tweet to the first 4 PM ET close after it was posted; drop near-duplicates within a stock-day. Prices from Yahoo Finance; volatility is the Parkinson estimator from the day's high and low.

[GUIDE] equinxx (card D1). Source and download:
- Kaggle dataset "equinxx/stock-tweets-for-sentiment-analysis-and-prediction", CC0, downloaded without login from the public HuggingFace mirror `khaihernlow/stock-tweets-for-sentiment-analysis-and-prediction`.
- Raw: 80,793 tweets, 64,479 distinct texts, 25 tickers, TSLA 46% of raw tweets, 2021-09-30 to 2022-09-29 (`topic/2026-10-13-equinxx-data-profile.md` lines 4–5).
- Why only 6 tickers: the other tickers have too few relevant tweets per day (for example NFLX has a median of 3); PG, MSFT and AMZN each contain the same 4,080 tweets (PG's tweets mention Amazon 90% of the time and Procter & Gamble 0.7%); only 2.0% of the 10,995 TSM tweets are about TSMC (the rest are about an esports team); 6,948 tweets are attached to several tickers (same profile, lines 18–21). Worth one sentence: earlier work using "25 companies" would include these duplicates.
- Prices: yfinance daily bars for the 6 stocks, SPY and ^VIX, download window 2021-08-01 to 2022-10-31 (actual 2,520 rows, 8 series, 2021-08-02 to 2022-10-28), wider than the tweets so the first day has 22 days of history and the last day has a next-day target; SPY trading days define the NYSE calendar (`data/processed/cleaning_report.txt` line 1).
- Earnings dates: yfinance `get_earnings_dates(limit=40)`, 29 in the price window (cleaning_report.txt line 19).
- No sampling at this stage: every tweet passes through the rules (`code/clean_equinxx.py`).

[GUIDE] equinxx cleaning steps and the count after each (cleaning_report.txt lines 2–6):

| Step | Tweets left |
|---|---:|
| Raw | 80,793 |
| Keep the 6 usable tickers | 54,566 |
| Drop exact duplicate texts within a ticker | 54,387 |
| Text mentions the company (cashtag or company name, for TSLA "$TSLA" or "Tesla", case-insensitive) | 53,449 |
| Drop near-duplicates within a stock-day (93 tweets) | 53,356 |

[GUIDE] equinxx details:
- Encoding repair: UTF-8 stored as Latin-1 (`text.encode("latin-1").decode("utf-8")`), then `html.unescape`; 45.4% of tweets needed a repair (cleaning_report.txt line 5).
- Near-duplicate key: lowercase, remove links, every digit to 0, collapse spaces; within a stock-day only the earliest copy is kept.
- Flags kept but not used to delete: at least 5 cashtags 12.2%, attached to several tickers 14.5%, replies 5.8%, template seen at least 5 times 1.3% (line 7). Links are replaced by `[URL]` in the text given to models.
- Day assignment: a tweet belongs to the first 16:00 ET close after it was posted; after-hours and weekend tweets go to the next trading day, so every tweet used for day t was public before day t's close (no look-ahead).
- Stock-days with at least 5 / 10 / 20 kept tweets: 1,249 / 856 / 459 (lines 8–10).

| Ticker | Kept tweets | Days with ≥ 10 tweets | Median tweets per day |
|---|---:|---:|---:|
| TSLA | 37,136 | 253 | 114 |
| AAPL | 4,717 | 186 | 14 |
| AMZN | 3,677 | 133 | 10 |
| NIO | 2,885 | 114 | 9 |
| META | 2,746 | 89 | 7 |
| AMD | 2,195 | 81 | 7 |

[GUIDE] (Source: cleaning_report.txt lines 11–18.) TSLA is 253 of 856 days (about 30%), which is why every result also has a without-TSLA version. Volatility persistence on this data: today's and yesterday's log volatility correlate 0.646 (profile document, lines 67–72).

[GUIDE] Top Companies (card D2). Source and download:
- Kaggle "Tweets about the Top Companies from 2015 to 2020", Metin et al., 2020 IEEE International Conference on Big Data, CC0; downloaded 2026-10-21 from the public link, no login; `archive.zip` 291,228,288 bytes, SHA-256 recorded (`topic/2026-10-21-e15-data.md` lines 15–19). Collected by the authors with Selenium searches by ticker.
- Files: `Tweet.csv` 3,717,964 rows; `Company_Tweet.csv` 4,336,445 tweet–ticker rows; 421,101 tweets are attached to more than one ticker (data.md lines 26–27, 33).
- The title says 2020 but the data end on 2019-12-31, so the COVID period is not included.
- GOOG and GOOGL are merged into GOOGL (a tweet tagged with both counts once).
- Prices: yfinance for the 5 stocks, SPY and ^VIX, 2014-10-01 to 2020-02-28, 1,362 rows per series, no missing trading day inside the tweet window (`data/processed_e15/cleaning_report.txt` lines 1–11).
- Earnings: `get_earnings_dates(limit=100)`, 110 dates in the price window (4 per company per year in 2015–2019, plus 1 each in 2014 and 2020), all announced after the close, so the reaction day is the next trading day (lines 30–36). 100 of the 110 fall in the tweet window.
- Cleaning reuses the same functions in the same order (`code/clean_e15.py` imports `repair()` from `clean_equinxx.py`); the cleaning script prints coverage only and no volatility, because the E15 analysis had to be fixed before any outcome was seen. Company patterns: GOOGL `\$GOOGL?\b|Google|Alphabet`, MSFT `\$MSFT\b|Microsoft`. `post_date` (Unix seconds, UTC) is converted to Eastern Time before day assignment.

[GUIDE] Top Companies cleaning steps (cleaning_report.txt lines 13–17; kept count = sum over tickers, lines 25–29):

| Step | Tweet–company rows left |
|---|---:|
| Raw (after merging GOOG into GOOGL) | 4,288,706 |
| Drop exact duplicate texts within a ticker | 3,797,911 |
| Text mentions the company (only 0.1% needed an encoding repair) | 3,768,619 |
| Assign to fully covered trading days (2,165 dropped; 2015-01-02 and 2020-01-02 have partial tweet windows) | 3,766,454 |
| Drop near-duplicates within a stock-day (315,352) | 3,451,102 |

[GUIDE] Top Companies details:
- 6,285 stock-days = 5 tickers × 1,257 trading days; every one has at least 10 kept tweets; 6,283 have at least 30 and 6,148 at least 100 (lines 11, 19–22).
- Median kept tweets per day: AAPL 708, TSLA 484, AMZN 425, GOOGL 345, MSFT 200; the smallest day is MSFT with 17 (lines 25–29).
- Flags among kept tweets: at least 5 cashtags 20.4%, several tickers 20.5%, replies 3.2%, template at least 5 times 4.7%, at most 5 words 3.7% (line 18). Bot-like tweets are flagged, not removed, because the rules had to match the first dataset exactly; a spam-free subset is a robustness check (Appendix C).
- This crowd is much more balanced than equinxx: debate LEAN averages +0.16 and 29.4% of days lean bearish (results/e15_qwen2.5-14b-instruct-q4_K_M.txt line 54).
- Why a second dataset: equinxx covers one year, is TSLA-heavy, and its held-out test set has only 194 stock-days; a different period, crowd and ticker set tests whether the result belongs to one year and one crowd.

## 4 Method

[GUIDE] 1 page. A small pipeline figure is worth the space (tweets, bull and bear analysts, judge, SPLIT and LEAN, regression), as on slide 1.

### 4.1 Measuring Disagreement

[GUIDE]
- Tweet level: a stance check, then a bullish probability per tweet from a single call or a bull–bear–judge debate; the daily Antweiler–Frank index AF = √(1 − B²). Say why it was replaced: AF is tied to sentiment B by its formula, and few tweets take a side.
- Day level (main): 30 tweets per stock-day, a simple random sample without replacement with a fixed seed, shown in posting order. The judge answers two questions on 0–100. Quote both exactly: SPLIT, "Judge the authors, not the stock: how divided are they about where {ticker} is heading? 0 = they all lean the same way, or none of them takes a side; 100 = they are evenly split, with real support on both sides." LEAN, "On balance, do the authors lean bullish or bearish on {ticker}? 0 = clearly bearish, 50 = balanced or no lean, 100 = clearly bullish."
- Debate: a bull analyst and a bear analyst each write at most 120 words, citing tweets by number and saying plainly when the tweets do not support their side; the judge reads the tweets and both cases. Direct: the judge reads only the tweets.
- Both argument or tweet orders are asked and averaged (v1). v2 averages three independent 30-tweet samples and adds STANCE, the share of tweets that take a side.
- Single-call variants: self-debate in one prompt; self-critique of the direct answer.

[GUIDE] Tweet-level measures in detail (used in E11; prompts in Appendix B.1):
- Every tweet first gets the stance question: "Is the author saying, or clearly implying, that {ticker}'s stock will go up or go down? Answer with exactly one lowercase word: yes or no." A reply starting with "yes" means the tweet takes a side. This wording was chosen on 6 tweets on 2026-10-18: a longer version that listed what does not count made the 4-bit 7B model answer "no" to everything, including a plainly bullish NIO tweet.
- Only stance tweets go on. Single call: "How likely is it that the author is bullish on {ticker} (expects it to go up) rather than bearish? Reply with only an integer from 0 to 100, where 100 = clearly bullish, 0 = clearly bearish, and 50 = no clear lean." Personas: the same question under three system prompts (retail day trader, long-term fundamental investor, cautious bank risk analyst), averaged. Debate: a bull argument and a bear argument ("Make the strongest possible case, in at most three sentences, that this tweet shows the author is {side} on {ticker}. Argue only that side, and use only what the tweet says."), then a judge ("Weigh both arguments against the tweet itself.") asked the same 0–100 question in both argument orders, averaged.
- Parsing: the first 1–3 digit integer, capped at 100, divided by 100, gives c, the probability the author is bullish. c > 0.5 counts as bullish, c < 0.5 as bearish, c = 0.5 is not counted. FinBERT uses its argmax label (positive bullish, negative bearish, neutral not counted).
- Daily index: B = (N_bull − N_bear)/(N_bull + N_bear), AF = √(1 − B²). Worked example for the paper: 4 bullish and 0 bearish give B = 1, AF = 0; 3 and 1 give B = 0.5, AF ≈ 0.87; 2 and 2 give B = 0, AF = 1.
- Why it was replaced: AF is a function of B by construction; 92.5% of stance tweets were bullish and 71.3% of the 792 days with a stance tweet had AF = 0 (carc/results/2026-10-20-full-qwen2.5-14b-instruct-q4_K_M/argument_audit.md lines 35–39); the median day has 5 stance tweets; the debate and the single call agree on the side of 96.6% of stance tweets, so the debate has almost nothing to change (results/e11_qwen2.5-14b-instruct-q4_K_M.txt lines 2–4).
- Earlier tweet-level definition (voided, Appendix A.5): the average per-tweet ambiguity d = 1 − |2c − 1|. It measures how two-sided each tweet is, not disagreement between investors: 2 strongly bullish and 2 strongly bearish tweets (c 0.95, 0.95, 0.05, 0.05) give d = 0.1, four ambiguous tweets (c ≈ 0.5) give d ≈ 1.

[GUIDE] Day-level measurement (E13 onward; prompts in Appendix B.2):
- System prompt: "You are a careful financial analyst. You read one day of tweets about one stock." The tweet block is a header ("Stock: {ticker}" and "Tweets about {ticker} posted after the previous market close and up to the close on {date} ({k} shown of {n}, in posting order):") followed by numbered tweets [1] … [k]; runs of whitespace are collapsed to one space.
- Sampling: K = 30. A day with more than 30 kept tweets gets `pandas.sample(30, random_state=seed)`, without replacement within the sample, then sorted by posting time (ties by text). A day with 30 or fewer tweets gets all of them. Different seeds are drawn independently, so two samples of the same day can share tweets (37% on equinxx, 8% on Top Companies; Appendix A.11).
- Why 30: 30 tweets are about 1,600 tokens, and with two arguments the judge prompt is about 2,200 tokens, which fits a 4,096-token context; on equinxx only 336 of 1,249 days needed sampling.
- Calls per sample in v1 (10): bull case, bear case, judge SPLIT and judge LEAN each with bull case first and with bear case first, direct SPLIT and direct LEAN each with tweets oldest first and newest first. Both arms are "asked twice and averaged", so the only difference between them is the debate.
- Both 0–100 questions end with `Reply with only {"score": <integer>}.` and Ollama constrains the reply to that JSON schema. Parse: first 1–3 digit integer divided by 100; if one order fails the other is used. Parse failures: 0 in E13 and 0 of 135,385 numeric answers in E15.
- Daily values: SPLIT = mean of the two orders / 100; LEAN = 2 × (mean of the two orders / 100) − 1, so −1 is bearish and +1 bullish.
- Why SPLIT and LEAN are asked separately: AF is tied to B by its formula; asking two questions lets LEAN be a control so the test is about disagreement beyond sentiment. Illustration (not a model output): 15 bullish and 15 bearish tweets should give SPLIT near 100 and LEAN about 50; 30 price alerts with no view should give SPLIT 0 and LEAN about 50, so LEAN alone cannot tell "fighting" from "silent".
- Prompt freeze: hash = first 16 hex digits of SHA-256 over the system prompt, every template, K, num_ctx, the token caps and the JSON schema. v1 hash `68e6378239b605f1`, frozen 2026-10-21 after a format pilot; the analysis scripts refuse to run if a record carries any other hash.

[GUIDE] v2 (E14, frozen hash `172f1d919fb472bb`):
- Three independent 30-tweet samples per day, averaged with equal weight: seed 0 (the v1 sample, its two orders averaged first), seed 2 (bull first, tweets oldest first) and seed 3 (bear first, newest first). The extra samples use one order each and 7 calls each: bull, bear, judge SPLIT, judge LEAN, direct SPLIT, direct LEAN, STANCE.
- STANCE: "What share of these tweets state or clearly imply a view on whether {ticker} will go up or go down? Answer with one integer from 0 to 100 (the percentage of the tweets shown)." It separates "nobody takes a side" from "everyone agrees", which both give SPLIT 0.
- Days with 30 or fewer tweets have no extra sample, so v2 = v1 there.
- Why m = 3 and not 2: the pre-registered rule required debate SPLIT test–retest ≥ 0.75; m = 2 reached 0.74 on all 100 days and on the 44 days with ≥ 100 tweets, m = 3 reached 0.83 and 0.85 (Section 6.2).
- The v2 hash is SHA-256 over [v1 hash, the STANCE text, the seed-to-order table].

[GUIDE] Single-call variants (E17, hash `b30aefd76bc230f6`, prompts in Appendix B.4): self-debate asks, in one call, for the strongest bullish evidence (at most 60 words, cite tweets, say plainly if none), the same for bearish, a check against the tweets (at most 40 words), then SPLIT and LEAN, as JSON with keys bull, bear, check, split, lean (reasoning first, numbers last). Self-critique shows the model its own earlier direct answers ("Your first answers were split = {s} and lean = {l}"), asks for a critique of at most 80 words against the tweets (tweets that support the other side, tweets that take no side), then final SPLIT and LEAN, as JSON with keys critique, split, lean. SPLIT and LEAN are word for word the v1 questions without the "Reply with only …" line. Token caps: self-debate 450, self-critique 260.

### 4.2 Forecasting Model

[GUIDE] Give the regression and define every term:

log σ(i,t+1) = α(i) + β1 log σ(i,t) + β2 mean5 log σ + β3 mean22 log σ + β4 log VIX(t) + β5 log(1 + tweets) + β6 earnings(t) + β7 earnings(t+1) + β8 LEAN + β9 |LEAN| (+ STANCE for v2) + γ SPLIT_abn + ε

SPLIT_abn is SPLIT minus the stock's mean over its previous 22 sampled days. Standard errors are clustered by day; γ is the test. Out of sample: refit every month on all earlier months and predict the next month. The baseline without any text explains about half of next-day volatility (test R² 0.495 on equinxx).

[GUIDE] Definitions for every term:
- σ is the Parkinson estimator from the day's high and low: σ = √((ln(High/Low))² / (4 ln 2)) ≈ 0.601 × ln(High/Low), floored at 1e-6 before the log. Worked example: high 210, low 200 gives σ ≈ 2.93%, log σ ≈ −3.53. It ignores overnight gaps (Section 8). Daily data were the only free option (yfinance keeps intraday data for 60 days only).
- α(i): one dummy per ticker (ticker fixed effects, no intercept), so the regression compares days within the same stock.
- mean5 and mean22: averages of log σ over days t−4…t and t−21…t (the HAR terms of Corsi's heterogeneous autoregressive model).
- log VIX(t): log of the day's VIX close, known at the close, so not a look-ahead.
- log(1 + tweets): all kept tweets that day (volume of talk, not content).
- earnings(t), earnings(t+1): dummies for today and tomorrow being an earnings reaction day (the first trading day after the announcement). E13 and E15 add them; E11 did not.
- LEAN and |LEAN| from the same arm as SPLIT; |LEAN| controls the strength of sentiment as well as its direction (added in E15; E13 controlled LEAN only).
- STANCE: only in v2.
- SPLIT_abn: SPLIT minus that stock's mean over its previous up to 22 sampled stock-days, using past data only; at least 5 past days are required, otherwise 0. It removes each crowd's permanent tone (for example NIO's crowd is almost always bullish), which fixed effects only remove if it never changes.
- Every text measure is z-scored over the full sample before entering, so γ is the change in next-day log volatility per 1 standard deviation.
- Standard errors clustered by trading day with the G/(G − 1) factor (G = number of days), normal p-values, two-sided. Same-day shocks hit several stocks at once.
- The test is γ (H1). For H2a both the debate and the direct SPLIT_abn enter (with both arms' LEAN and |LEAN|), and the test is the debate coefficient.

[GUIDE] Controls actually used in each experiment (they differ, so say which):
- E11 (tweet level, 856 days): ticker FE, log σ, 5-day and 22-day means, log VIX, log(1 + tweets), share of stance tweets, log(1 + stance tweets), and a no-stance-day flag (64 days had no stance tweet; their AF was set to the full-sample mean). No earnings dummies, no sentiment control in the primary test.
- E13 (equinxx day level, 1,249 days): ticker FE, log σ, 5-day and 22-day means, log VIX, log(1 + all kept tweets), earnings today and tomorrow (23 and 23 rows), and the same arm's LEAN. The tweet-level arms in E13 also get the stance controls, with SD and MEAN shrunk toward the 22-day mean with weight n/(n + 5).
- E15 (Top Companies, 6,285 days): the E13 controls plus |LEAN|; v2 adds STANCE. Earnings rows: 100 today, 100 next day.

[GUIDE] Out-of-sample schemes:
- E11 and E13: rolling monthly forecast, each month fitted on all earlier months, the first 4 months used for training only (E11 n 626 forecasts, E13 n 912).
- E15: same, the first 12 months training only (n 5,030; without TSLA n 4,024).
- MSE gain = MSE(controls) − MSE(controls + SPLIT), positive means the measure helps; 95% CI from a block bootstrap over trading days, 1,000 draws, seed 0.
- H2b compares the rolling forecasts of "controls + debate" and "controls + direct" with a Diebold–Mariano test using Newey–West standard errors with 5 lags (E13: 188 days; E15: 1,006 days).
- Earlier experiments (P1, P2, V1, E11 secondary) also report a chronological 70/30 split: training before 2022-06-14 (662 stock-days), testing from 2022-06-14 (194 stock-days), test R² relative to the test-set mean, 95% CI of the MSE change from a block bootstrap over test days (2,000 draws).

[GUIDE] Baseline without text (card P1; results/vol_baseline.txt lines 1–20). Panel of 1,518 stock-days, 2021-09-30 to 2022-09-30; text universe = the 856 stock-days with ≥ 10 kept tweets (train 662, test 194). Ordinary least squares, day-clustered SE.

| Model (text universe, 856 days) | R² train | R² test | MSE test |
|---|---:|---:|---:|
| B0: ticker FE + log σ_t | 0.492 | 0.429 | 0.1249 |
| B1: B0 + log VIX + log(1 + tweets) | 0.544 | 0.438 | 0.1228 |
| B2: B1 + 5-day and 22-day means | 0.562 | 0.495 | 0.1104 |

[GUIDE] Baseline notes:
- On all 1,518 stock-days: B0 0.522 / 0.374 / 0.1172; B1 0.573 / 0.404 / 0.1117; B2 0.587 / 0.458 / 0.1016 (lines 13–15).
- B1 coefficients (train, day-clustered SE): log σ_t 0.307 (0.053), log VIX 0.619 (0.104), log(1 + tweets) 0.034 (0.037, not significant): the amount of talk adds almost nothing, so any gain from disagreement has to come from content (lines 18–20).
- The "R² about 0.54" quoted at the October 14 TA meeting was B1's training R²; from then on we report test R² and use B2 as the bar.
- With 194 test stock-days every increment has a wide interval; this is one reason the later experiments moved to rolling monthly forecasts.
- What it does not show: B2 is not the best possible volatility model (no intraday data, no option-implied volatility); it is an honest, standard bar.

### 4.3 Model and Compute

[GUIDE] Qwen2.5-14B-Instruct, 4-bit (Q4_K_M), run locally through Ollama on one RTX 4070 Ti; temperature 0, fixed seed; numeric answers constrained to JSON (no parse failures in the main run). FinBERT as a non-LLM baseline. Scale: tweet level about 182,000 calls; main day-level run 177,083 calls in 31.5 hours; no paid API.

[GUIDE] Settings shared by every main run: Ollama tag `qwen2.5:14b-instruct-q4_K_M` (llama.cpp 4-bit K-quant, needed to fit the 12 GB card), one Windows PC with an RTX 4070 Ti, temperature 0 (greedy), Ollama seed 0. Tweet-level runs: num_ctx 2048, 4 parallel workers (`OLLAMA_NUM_PARALLEL=4`), numeric answers capped at 8 tokens, arguments at 160. Day-level runs: num_ctx 4096, 2 workers (4 workers with a 4,096-token KV cache plus the model may not fit in 12 GB), arguments capped at 300 tokens, numeric answers at 16 tokens with the JSON schema. The only exception to temperature 0 is the X3 "three independent samples" arm (temperature 1.0, seeds 1, 2, 3). Why local models only: the group had no API budget, and local models let us fix temperature and seed.

[GUIDE] Calls and run time per main run (sources in parentheses):

| Run | What | Calls | Time | Longest prompt |
|---|---|---:|---|---:|
| E11 tweet level, equinxx, 49,923 tweets | 2 calls per tweet (stance, single) + 7 per stance tweet (3 personas, bull, bear, judge × 2 orders) | 95,363 new + 86,544 reused from the first full run = 181,907 | phase 1 68.4 min, phase 2 187.4 min, plus about 4 h for the reused run | 566 tokens |
| E13 day level, equinxx | 10 calls × 1,349 records (1,249 days + 100 retest days) | 13,490 (+ 2 format pilots of 200 calls each) | 123.3 min, about 5.5 s per day | 2,947 tokens |
| E14 extra samples, equinxx | 400 samples × 7 + 200 STANCE (14B); 200 × 10 (7B) | 3,000 (14B) + 2,000 (7B) | 37.3 + 2.7 + 13.4 min, about 53 min | 2,901 tokens |
| E15 replication, Top Companies | v1 6,285 × 10; v2 12,564 × 7; STANCE 6,285 × 1; spam-free 2,000 × 10; speed test 200 | 177,083 | 2.1 + 594.6 + 1,037.6 + 70.0 + 186.1 min, about 31.5 h | 3,027 tokens |
| E16 ablation | 400 records × 6 | 2,400 | 13.4 min, 2.0 s per record | 2,771 tokens |
| X3 extra runs | 1,200 tweets (3,880 calls) + 600 samples × 7 (4,200) | 8,080 | resumed run 55.6 min (2.4 + 6.8 + 46.4) | 448 (tweets), 2,742 (samples) |
| E17 self-debate and self-critique | 1,200 samples × 2 arms | 2,400 | 75.4 min | 2,823 tokens |

[GUIDE] Sources and extra facts for the table:
- E11: carc/full_all_14b.log lines 131, 165, 166; prompt tokens 15,550,750, generated 1,291,365 for the new calls; 25,502 tweets were new and 24,421 were reused by matching (ticker, trading day, timestamp, text); 181,907 = 49,923 × 2 + 11,723 × 7.
- E13: carc/e13_full.log lines 58–59; prompt tokens 17,241,976, generated 410,107; input file `days.jsonl` SHA-256 `a3674351…675c`.
- E14: carc/e14_run.log lines 22, 33, 34, 45, 46.
- E15: carc/e15_run.log lines 6, 7, 263, 769, 1024, 1107, 1108; planned 177,097 calls, 14 fewer because one fewer day had extra samples (1 × 2 × 7); 19 arguments hit the 300-token cap and 119 switched to Chinese midway, all kept as in E13; input `e15_days.jsonl` 20,849 lines, SHA-256 `56a5bfd7…28f8e2`. v2 took about 17 hours of the 31.5.
- E16: carc/e16_run.log lines 20–22 (pre-run estimate was 40 minutes; fast because the arguments were reused and only numbers were generated).
- X3: results/explore_1118b.txt line 48 and carc/extra_1118_run.log lines 4–46. The first attempt stopped at 400 of 1,200 tweets after 2.2 minutes; 406 were done when it resumed.
- E17: carc/e17_run.log; 3,707,137 prompt and 310,343 completion tokens; 3.8 s per stock-day as logged.
- FinBERT: `ProsusAI/finbert`, one forward pass per tweet (49,923), batch 128, truncated at 96 tokens, on an Apple-silicon GPU (MPS); run time not recorded.
- Pilots and the voided first full run are in Appendix A.3 and A.5.

## 5 Experiments, Hypotheses and Evaluation

[GUIDE] 1 page.

### 5.1 Experiments

| Experiment | Data | What it tests |
|---|---|---|
| Tweet-level disagreement | equinxx, 49,923 tweets, 856 days | Antweiler–Frank disagreement and next-day volatility |
| Day-level, first dataset | equinxx, 1,249 days | SPLIT and next-day volatility; debate vs direct |
| Three-sample averaging | equinxx, 100 days, 6 samples each | How many samples make SPLIT stable (defines v2) |
| Day-level, replication | Top Companies, 6,285 days | Confirmatory test with v1 and v2, fixed in advance |
| Tweet labels vs humans | 100 tweets, 5 annotators | Stance and direction labels vs humans |
| Day ratings vs humans | 40 days, 3 raters | SPLIT vs human ratings of disagreement |
| Single-call self-critique | 200 days, 6 samples each | The instructor's question at the final presentation |

[GUIDE] Timeline and pre-registration status, for the team (state these honestly in the report; the midterm feedback praised the honest redesign):

| Experiment | Dates | Status |
|---|---|---|
| E11 tweet level | designed 2026-10-20 before any real result; run 2026-10-20; analysed once 2026-10-20 19:30 | pre-registered, but redesigned after the first main test (first full run) was voided and its test set seen |
| E13 day level, equinxx | pre-spec 2026-10-20; prompts frozen 2026-10-21 (hash `68e6378239b605f1`); run 2026-10-20 22:39 to 10-21 00:42; analysed once 10-21 | pre-registered; designed after seeing E11 |
| E13 power analysis | 2026-10-20 | part of the E13 pre-spec; used no E13 measurement |
| E14 v2 choice | 2026-10-21 (run 10:47–11:41) | pre-registered rule for m; read no prices |
| E15 replication | designed 2026-10-21; run 10-21 to 10-23; analysed once 2026-10-23 | pre-registered, confirmatory |
| E16 ablation | 2026-10-23 | comparisons and expectations written in advance; descriptive only |
| M1 cost and reliability | 2026-10-23 | exploratory |
| M2 upper bound | rules fixed 2026-10-28, two changes the same day before the real run | pre-specified, but E15's outcome had been seen, so not a new test |
| E12 and H2c human labels | sheets made 2026-10-21 and 2026-10-23; interpretation rules final 2026-11-09; real comparison run once 2026-11-10 | interpretation pre-registered |
| X1–X5 extra analyses | 2026-11-17 and 11-18 | exploratory, after all pre-registered tests |
| E17 self-critique; what the debate changes; without TSLA | 2026-11-23 | E17 rules and hash `b30aefd76bc230f6` fixed before the run; the other two descriptive |

### 5.2 Hypotheses

[GUIDE] Each a full sentence that can be true or false.

H1 (RQ2): Abnormal debate SPLIT predicts next-day log volatility beyond the controls and sentiment.

H2 (RQ2): Debate SPLIT adds predictive information beyond direct SPLIT.

H3 (RQ1): Debate SPLIT is more reproducible across independent tweet samples than direct SPLIT.

H4 (RQ1): Debate SPLIT is closer to human ratings of disagreement than direct SPLIT.

[GUIDE] Where each hypothesis is tested: H1 in E11 (tweet-level AF), E13 and E15 (primary), with M2 as the noise-corrected bound. H2 is H2a (debate coefficient with direct SPLIT also in the model) and H2b (Diebold–Mariano) in E13 and E15. H3 in E13 (retest on 100 days), E14, M1, X3, E16 and E17. H4 in E12 (tweets) and H2c (days), with X2, X3 and E17 as descriptive additions.

### 5.3 Evaluation

[GUIDE] Metrics: day-clustered t-tests with Holm correction over v1 and v2; out-of-sample R² and MSE gain with bootstrap intervals; Diebold–Mariano; test–retest Spearman across independent samples with day-bootstrap intervals; MAE and Spearman against the mean of three raters; tokens per reading. Pipeline checks on shuffled targets before every real run.

Midterm feedback: "The human annotation plan is small so say how you will interpret it." State the rules fixed before scoring: a difference counts only if its bootstrap interval excludes zero and the permutation test passes; the human comparison is interpreted only if the three raters agree (ICC(2,3) at least 0.50); agreement between raters is the ceiling; results are also reported without TSLA.

[GUIDE] RQ2 rules in full:
- Significance: two-sided α 0.05 on day-clustered t-tests with normal p-values.
- Holm families: E11, one family of 4 arms (debate, single, persona, FinBERT). E13, H1 primary is a single test; H1 secondary is one family of 5 (direct SPLIT and the 4 tweet-level SD measures); H1 and H2a are not pooled. E15, H1 primary is a family of 2 (v1, v2): the smaller p is multiplied by 2, the larger takes max(previous, p × 1); H1 secondary (direct SPLIT, v1 and v2) and H2a (v1, v2) are separate families of 2. The stricter Holm step is α 0.025, which the E15 power analysis used.
- Out-of-sample gain counts only if the 95% bootstrap interval of the MSE gain excludes 0.
- Descriptive rows required by the E15 pre-spec: the share of SPLIT's variance left after the controls (1 − R² of SPLIT_abn on all controls), the strict E13 replication (LEAN only, no |LEAN|), and measurement correlations. Secondary outcomes (next-day log volume with volume HAR controls, mean log volatility over the next 5 days) are outside every correction family.
- Robustness rows, all listed in advance: level instead of abnormal; day fixed effects instead of VIX; without earnings-reaction rows; without TSLA; per ticker; without LEAN and |LEAN|; 2015–2017 vs 2018–2019; a spam-free subset (Appendix C).
- Pipeline check: before every real analysis the whole script was run with next-day volatility shuffled within each ticker (`default_rng(0)` in E13), where no real relation can exist. Results: E11 t 0.21–0.57 for the 4 arms (results/e11_qwen2.5-14b-instruct-q4_K_M_SHUFFLED.txt lines 10–13; note this check ran before phase 2 had finished, with 5,386 stance tweets); E13 H1 t 0.45, H2a t 0.51; E15 H1 t −1.39 and −1.45, Holm p 0.294; E15 without TSLA also checked first (results/e15_qwen2.5-14b-instruct-q4_K_M_SHUFFLED_noTSLA.txt).
- Upper bound rules (M2) are in Section 6.1.

[GUIDE] RQ1 rules in full (`topic/2026-11-09-rq1-annotation-prespec.md`, final 2026-11-09, before any model–human comparison was computed):
- E12 human answer: a label counts as the majority only if at least 3 of 5 annotators chose it; 2-2-1 ties do not enter direction comparisons.
- E12 main comparison: among the 25 tweets where the single call and the debate point in opposite directions, keep those with a bullish or bearish human majority; exactly one method is right on each, so the test is a two-sided exact sign test (equivalent to McNemar), α 0.05. With 20 items one method needs at least 15 (75%) right; with 18 items, 14 (78%). Tweets where one method gives exactly 0.5 are not scored (the earlier script `e12_score.py` counted a tie as wrong, which penalised the debate, 12 of the 15 ties being debate ties).
- E12 permutation test (added before reading real data): shuffle the human labels across the 100 tweets 10,000 times (seed 0, the same permutation for all 5 annotators), recompute the share the single call gets right, two-sided p = share of |permuted − permuted mean| ≥ |observed − permuted mean|. Why: on shuffled labels the sign test alone was "significant" 32.0% of the time, because humans and the single call both lean bullish; with the permutation test it was 4.5% (results/rq1_SHUFFLED.txt line 52).
- E12 reading: sign test and permutation both significant → reads better; sign test only → only shares the overall lean; sign test not significant → cannot tell.
- E12 ceiling: each annotator against the majority of the other 4 (leave one out); a model inside that range has reached human level. Strata are weighted back to the population (agree 5,195 tweets, differ 191).
- H2c human answer: mean of the 3 raters' Divided scores, divided by 100.
- H2c gate: ICC(2,3) below 0.50 → no method verdict; 0.50–0.75 usable with a caveat; at least 0.75 reliable. ICC(2,1) = (MSR − MSE)/[MSR + (k − 1)MSE + k(MSC − MSE)/n], ICC(2,k) = (MSR − MSE)/[MSR + (MSC − MSE)/n], two-way random effects, absolute agreement, n 40 days, k 3 raters (MSR between days, MSC between raters, MSE residual).
- H2c main comparison: on the 20 differ days, seed-0 v1 readings (the tweets the raters read), mean of |debate − human| − |direct − human|; 95% CI from 10,000 day-bootstrap draws (seed 0); whole interval below 0 → debate closer, above 0 → direct closer, containing 0 → cannot tell. Plus a permutation test shuffling the 40 human means across days 10,000 times (seed 0), added after the shuffled-label check showed the bootstrap alone was "significant" 28.5–29.5% of the time (the debate's lower overall level was rewarded), and before the real data were read. With the permutation test the false-positive rate was 3.5% (rq1_SHUFFLED.txt line 53).
- Secondary, descriptive only: Spearman with the human mean on the 20 random days and all 40 days; no test of the difference between methods (power too low: smallest detectable Spearman with 80% power is 0.49 for 30 days, 0.43 for 40, 0.35 for 60; results/e13_power.txt lines 38–40).
- Without TSLA (required by the feedback, part of the pre-spec): E12 main comparison keeps 11 of the 25 opposite tweets (10 of 11 would be needed); E12 secondary keeps 46 tweets; H2c differ stratum keeps 3 days, so the main comparison is not made; H2c random keeps 13 days and all 40 keep 16. If the two versions disagree, the full sample is the main result and the change is reported.
- Leave one rater out: E12 drop each of the 5 annotators (still ≥ 3 of the remaining 4 for a majority); H2c drop each of the 3 raters (mean of 2). If any drop changes the conclusion, say the conclusion depends on one rater.
- E12 and H2c measure different things (one tweet's stance vs how divided a day is) and are reported separately even if they disagree.
- MAE against the raters (H2c, X2, X3, E17) was added on 2026-11-18 and is exploratory.

[GUIDE] Reliability and cost rules:
- Test–retest = Spearman correlation across days between readings from two independent 30-tweet samples of the same day; 95% CI from a bootstrap over days (2,000 draws, seed 0, in E14, E16, E17, X3, X4 and the equinxx rows of cost_reliability.py; 500 draws for its Top Companies intervals).
- E14 rule for m: the smallest m in {2, 3} with debate SPLIT retest ≥ 0.75 on all 100 days and on the 44 days with ≥ 100 tweets; otherwise 3.
- E17 rule: two arms differ only if the paired day-bootstrap interval of the difference excludes 0; otherwise "cannot tell".
- E16: point estimates and day-bootstrap intervals only, with expectations written before any output was seen.
- Cost: tokens per reading = prompt + completion tokens reported by Ollama, summed over the calls one reading needs (debate SPLIT = bull + bear + judge). Ollama may under-report prompt tokens when it reuses a cached prefix (noted in cost_reliability.py).

## 6 Results

[GUIDE] 2 pages.

### 6.1 RQ2: Does Disagreement Predict Volatility?

[GUIDE] Lead with the answer: no.

Table 1. Replication on Top Companies, 6,285 stock-days; rolling monthly out-of-sample forecasts.

| Measure | Baseline OOS R² | With SPLIT | H1 t | H1 Holm p | Without TSLA: Holm p | Without TSLA: OOS R² |
|---|---|---|---|---|---|---|
| Debate, 1 sample (v1) | 0.5483 | 0.5485 | 1.86 | 0.127 | 0.469 | 0.4158 → 0.4158 |
| Direct, 1 sample (v1) | 0.5477 | 0.5478 | 1.85 | 0.130 | 0.634 | 0.4162 → 0.4159 |
| Debate, 3 samples + STANCE (v2) | 0.5508 | 0.5505 | 0.35 | 0.729 | 0.756 | 0.4188 → 0.4185 |
| Direct, 3 samples + STANCE (v2) | 0.5502 | 0.5500 | 0.27 | 0.787 | 0.826 | 0.4182 → 0.4179 |

[GUIDE] Other numbers for this section:
- H2, debate beyond direct: Holm p 0.243 (v1) and 0.604 (v2); without TSLA 0.642 and 0.642. Day-by-day forecast comparison (Diebold–Mariano): p 0.350 (v1), 0.379 (v2).
- Sentiment check: without the LEAN and |LEAN| controls, debate SPLIT looks significant (t 4.18 for v1, 2.69 for v2; without TSLA 3.59 and 3.02). With them it is not. On equinxx the same happens: tweet-level disagreement is significant alone (t 2.10 to 2.62) and disappears once sentiment is controlled; day-level SPLIT goes from t 1.97 to 1.08 (p 0.281), and debate adds nothing beyond direct (p 0.279).
- First dataset, tweet level: with sentiment not yet in the model, the single-call and persona disagreement indices pass Holm correction in-sample (p 0.035), the debate index does not (p 0.071); none improves out-of-sample R² (0.5129 → 0.5097–0.5110).
- Noise-corrected upper bound: even with sampling noise removed, disagreement explains at most 0.88% of the variance of next-day volatility (ΔR² 0.0088), less than VIX alone adds (0.0116); with shuffled targets the bound is about the same (0.0095).

[GUIDE] E11, tweet-level disagreement on equinxx (pre-registered; results/e11_qwen2.5-14b-instruct-q4_K_M.txt). Data:
- 856 stock-days with ≥ 10 kept tweets, all 49,923 of their tweets (no sampling: `--cap 0`); by ticker TSLA 253, AAPL 186, AMZN 133, NIO 114, META 89, AMD 81 days.
- 11,723 tweets (23%) take a side; median 5 stance tweets per day; 64 days have none. Debate and single call agree on the side of 96.6% of stance tweets (debate vs persona also 96.6%).
- Tweets were scored in round-robin order (every day's first tweet, then every day's second, …) so a stopped run still covers all days. FinBERT scored all 49,923 tweets.

[GUIDE] E11 setup and procedure: model and calls in Section 4.3; regression log σ(t+1) = α(i) + controls + β·AF_z + ε with the E11 controls (Section 4.2); one Holm family over 4 arms; rolling monthly OOS (first 4 months training, n 626) with a 1,000-draw day-block bootstrap, seed 0; 70/30 split (cut 2022-06-14, 194 test stock-days) for comparability with the first full run. Pre-listed robustness: shrunk AF with p = (N_bull + 1)/(N_bull + N_bear + 2) (a Beta(1,1) prior); counts pooled over 3 days; only days with ≥ 5 stance tweets; without TSLA; controlling for B; the standard deviation of c. Secondary measure log(1 + bearish stance tweets) and secondary targets (next-day log volume, mean log volatility over the next 5 days) were added on 10-20 before the analysis.

| E11, 856 days | Debate | Single call | 3 personas | FinBERT |
|---|---|---|---|---|
| Primary: coef (se), t | 0.0256 (0.0122), 2.10 | 0.0299 (0.0118), 2.53 | 0.0324 (0.0123), 2.62 | −0.0028 (0.0140), −0.20 |
| p / Holm p | 0.036 / 0.071 | 0.011 / 0.035 | 0.009 / 0.035 | 0.840 / 0.840 |
| In-sample ΔR² (controls only R² 0.5571) | 0.0019 | 0.0027 | 0.0032 | 0.0000 |
| Rolling OOS R² (base 0.5129) | 0.5109 | 0.5097 | 0.5103 | 0.5110 |
| Rolling ΔMSE [95% CI] | −0.00049 [−0.00237, +0.00145] | −0.00078 [−0.00361, +0.00198] | −0.00062 [−0.00393, +0.00267] | −0.00045 [−0.00077, −0.00012] |
| 70/30 test R² (base 0.4892) | 0.4849 | 0.4800 | 0.4765 | 0.4891 |
| t controlling for net bullishness B | 0.70 | 1.70 | 1.72 | −0.06 |

[GUIDE] E11 more results:
- Debate and single together: debate t 0.24, single t 1.36 (line 14).
- Secondary measure log(1 + bearish stance tweets): t 2.16 (Holm p 0.062), 2.38 (0.054), 2.47 (0.054), FinBERT 1.68 (0.093) (lines 42–45). Bearish voices carry about the same "signal" as AF, so AF mostly means "a bearish tweet appeared today".
- Robustness rows and secondary targets are in Appendix C.
- Meaning: a small positive in-sample association (ΔR² 0.002–0.003), significant after Holm for single and persona but not debate, nothing for FinBERT; no out-of-sample gain (every arm makes the rolling and the 70/30 forecasts slightly worse); most of it is net bullishness B. It does not show that disagreement predicts volatility, nor that the debate is better (96.6% agreement on sides). Next step: move the debate to the stock-day level, ask disagreement and sentiment separately, add earnings controls, run a power analysis, and widen the sample to ≥ 5 tweets (E13).

[GUIDE] E13, day-level debate vs direct on equinxx (pre-registered, `topic/2026-10-20-e13-prespec.md`; results/e13_qwen2.5-14b-instruct-q4_K_M.txt). Data:
- 1,249 stock-days with ≥ 5 kept tweets (E11's 856 plus 393 days with 5–9 tweets, 2,791 tweets, none of them TSLA). These days hold 52,714 kept tweets; 21,217 were shown to the model.
- 336 days had more than 30 tweets and were sampled (seed 0); the rest were read in full.
- Retest sample: 100 days drawn with `default_rng(1)` without replacement from the days with more than 30 tweets, re-read with a second sample (seed 1), used only to measure sampling noise. Input = 1,249 + 100 = 1,349 records.
- Records were run in random order (`default_rng(0)`), main sample first.

[GUIDE] E13 setup and procedure:
- Format pilot on 20 random main-sample days (seed 0). Pilot 1 (hash `ad1b424415dc70e5`) failed: with about 2,000-token prompts the model began "Based on the analysis…" and ran out of its 8 tokens before giving a number (parse rate 0–30%). Only the format changed: the `{"score": <integer>}` line plus Ollama's JSON schema, number cap 8 → 16 tokens, argument cap 220 → 300. An intermediate hash `64e2d04e78f3d349` crashed because the braces were read as `str.format()` placeholders; after escaping, hash `68e6378239b605f1` parsed 20 of 20 and was frozen.
- After the run, a check of the replies only (no volatility): parse rate, argument length, Chinese text, truncation, concession (carc/e13_pilot_check.py --full).
- H1: log σ(t+1) = α(i) + controls + δ·LEAN_debate + β·SPLIT_debate_abn + ε, test β. H2a: add LEAN_plain and SPLIT_plain_abn, test the debate coefficient. Holm only within the secondary family of 5. Rolling OOS from month 5 (912 rows). H2b Diebold–Mariano, 5 lags. Shuffled-target check first; the analysis script refuses records with any hash other than the frozen one.

[GUIDE] E13 results (controls-only in-sample R² 0.5974, n 1,249):
- H1 primary: coef +0.0121 per SD, 95% CI [−0.0099, +0.0342], t 1.08, p 0.281, ΔR² 0.0004 (line 6).
- H1 secondary, every Holm p 1.000: direct SPLIT t 0.39; tweet-level SD of c, debate 0.79, single 0.93, persona 1.15, FinBERT −0.65 (lines 9–13).
- Rolling OOS: debate MSE gain −0.00013 [−0.00116, +0.00092] (R² 0.5711 → 0.5706); direct −0.00038 [−0.00096, +0.00023] (0.5700 → 0.5684) (lines 16–17).
- H2a: debate beyond direct +0.0133, t 1.08, p 0.279; direct beyond debate t −0.04, p 0.969 (lines 20–21). H2b: DM 0.48, p 0.632, 188 days (line 23).
- Without the LEAN control the debate SPLIT has t 1.97 (line 32). Robustness and secondary targets in Appendix C.
- Measurement (no outcome; lines 42–46): order agreement SPLIT debate 0.88, direct 0.83; LEAN 0.97 and 0.92; second sample (100 days) SPLIT debate 0.58, direct 0.63; debate vs direct SPLIT 0.68; SPLIT vs |LEAN| debate −0.49, direct −0.32; a side concedes no support (bull 16.4%, bear 59.4%), and when one does the debate SPLIT averages 0.138 vs 0.407. Median debate SPLIT 10 (bull first) and 20 (bear first), direct 30; median argument length 89 (bull) and 78 (bear) words; 5 arguments switched to Chinese; none hit the 300-token cap (carc/results/2026-10-21-e13-day-qwen2.5-14b-instruct-q4_K_M/pilot_check.txt lines 5–18). Parse failures 0 on all 8 numeric questions (line 47).
- Meaning: H1 and H2a not supported; the apparent signal is sentiment, as in E11; E11's Holm-significant tweet-level arms fall to t 0.93–1.15 once earnings and sentiment are controlled and the measure is made abnormal; the debate works as designed at the measurement level (stable across orders, lowers SPLIT when a side concedes). It does not show "no effect": the 0.58 retest means measurement noise shrinks a detectable ΔR² to about six tenths of its true size, so the power analysis was optimistic (corrected statement in the E13 pre-spec §11), and SPLIT and |LEAN| correlate −0.83 on the E14 evaluation days. The only p below 0.05 is the direct arm on 5-day volatility (t 2.44, p 0.015, uncorrected, one of 4 secondary-target tests), descriptive only. Next: average several samples (E14) and replicate on a larger, more balanced dataset (E15).

[GUIDE] E15, the confirmatory replication on Top Companies (pre-registered, `topic/2026-10-21-e15-prespec.md`; results/e15_qwen2.5-14b-instruct-q4_K_M.txt). Data:
- All 6,285 stock-days; v1 reads the seed-0 sample, v2 adds seeds 2 and 3. Three days have 30 or fewer tweets (MSFT 2019-06-18 with 17, TSLA 2016-01-08 with 18, TSLA 2015-12-08 with exactly 30), so 6,282 days × 2 = 12,564 extra samples.
- Spam-free subset: 2,000 random days (`default_rng(0)`), 30 tweets drawn (seed 0) only from tweets with fewer than 5 cashtags (3 of these days had fewer than 30 such tweets and use all), full v1. This subset uses same-day values, not abnormal, because random days have no 22-day history.
- Each run part (v1, v2, STANCE, spam-free) ran in random order (`default_rng(1)`). Before any volatility was read: record counts and IDs matched the input, one hash per file (v1 and spam-free `68e6378239b605f1`, v2 and STANCE `172f1d919fb472bb`), parse failures 0 of 135,385, median argument 84 words.

[GUIDE] E15 setup and procedure: controls in Section 4.2 (with LEAN and |LEAN|, plus STANCE in v2). H1 primary = debate SPLIT_abn, once for v1 and once for v2, Holm over the two; H1 secondary = direct SPLIT_abn, Holm over v1 and v2; H2a = debate coefficient with direct also in, Holm over v1 and v2; H2b = Diebold–Mariano, 5 lags, 1,006 days; rolling OOS with 12 training months (n 5,030), 1,000-draw day-block bootstrap. The power analysis used only prices and controls (Appendix A.6 covers the E13 one; the E15 one is below).

[GUIDE] E15 results (controls-only in-sample R² 0.5325 for v1, 0.5350 for v2; n 6,285):
- H1 v1: coef +0.0116 (se 0.0062), 95% CI [−0.0006, +0.0238], t 1.86, p 0.063, Holm p 0.127, ΔR² 0.0003. H1 v2: +0.0022 (se 0.0063), CI [−0.0101, +0.0144], t 0.35, p 0.729, Holm p 0.729, ΔR² 0.0000 (lines 6–7).
- H1 secondary (direct): v1 +0.0113, t 1.85, p 0.065, Holm p 0.130; v2 +0.0019, t 0.27, Holm p 0.787 (lines 9–10).
- Variance of SPLIT_abn left after the controls: v1 debate 0.635, direct 0.697; v2 debate 0.646, direct 0.551 (lines 12–15). So, unlike E13, the controls did not use up the measure.
- Strict E13 replication (v1, LEAN only): +0.0118, CI [+0.0012, +0.0224], t 2.18, p 0.029, descriptive, not in any family (line 17).
- OOS: v1 debate MSE gain +0.00005 [−0.00012, +0.00024]; v1 direct +0.00004 [−0.00019, +0.00025]; v2 debate −0.00009 [−0.00021, +0.00003]; v2 direct −0.00005 [−0.00014, +0.00005] (lines 20–23; R² values in Table 1).
- H2a: v1 β debate +0.0103 (se 0.0066), t 1.55, p 0.121, Holm p 0.243 (direct beyond debate t 0.78); v2 +0.0035, t 0.52, Holm p 0.604 (direct beyond debate t −0.14) (lines 26–27). H2b: v1 mean daily loss difference +0.000220, DM 0.93, p 0.350; v2 +0.000174, DM 0.88, p 0.379 (lines 29–30).
- Without LEAN and |LEAN|: t 4.18 (v1) and 2.69 (v2, still controlling STANCE) (line 40). Other robustness rows in Appendix C.
- Measurement (lines 51–56): v1 vs v2 debate SPLIT 0.80, direct 0.89; debate vs direct 0.74 (v1), 0.82 (v2); SPLIT vs |LEAN| −0.41 (v1 and v2); SPLIT vs STANCE 0.55; bull concedes 16.7%, bear 49.7%; debate SPLIT 0.190 when the bear concedes vs 0.435 when not; mean gap between the two orders 0.057.
- Power, computed before any measurement existed (results/e15_power.txt): rejection rate with no effect 0.047; at α 0.025 and a true ΔR² of 0.001, power 0.87 for v2 (assumed reliability 0.83) and 0.71 for v1 (0.58); 80% power at true ΔR² 0.0009 (v2) and 0.0012 (v1). Correction written after the run (pre-spec §7): the reliability that matters is that of the within-stock abnormal change, about 0.24 for one debate sample (0.33 direct), which by Spearman–Brown gives about 0.49 for v2 and 0.25 for v1, so 80% power needs a true ΔR² of about 0.0015 (v2) and 0.003 (v1). Still about 4–5 times the power of E13 (about 0.005).
- Meaning: H1 and H2a not supported on a new period, crowd and ticker set; the "signal" is sentiment for the third time. v1 comes closer to significance than the more reliable v2, the opposite of what a real disagreement signal predicts (v2 also controls STANCE, which correlates 0.55 with SPLIT, or v1's margin is noise; v2 changed two things at once, so these cannot be separated). Correct phrasing: a reasonably powered null; disagreement beyond sentiment contributes about ΔR² 0.002 or less. It says nothing about whether SPLIT is measured correctly (that is RQ1).

[GUIDE] E15 without TSLA (`python e15_analysis.py --drop-ticker TSLA`; results/e15_qwen2.5-14b-instruct-q4_K_M_noTSLA.txt; shuffled-target version run first). 5,028 stock-days, AAPL, AMZN, GOOGL, MSFT; 80 earnings rows today and 80 next day.
- H1 v1: +0.0082 (se 0.0069), CI [−0.0053, +0.0217], t 1.19, p 0.235, Holm p 0.469 (controls R² 0.4162). v2: +0.0023, t 0.31, p 0.756, Holm p 0.756.
- H1 secondary (direct): v1 t 1.00, Holm p 0.634; v2 t −0.22, Holm p 0.826.
- H2a: v1 t 0.99, p 0.321, Holm p 0.642; v2 t 0.55, p 0.583, Holm p 0.642. H2b: DM −0.15, p 0.879 (v1); 0.72, p 0.472 (v2).
- OOS (n 4,024): v1 debate MSE gain +0.00000 [−0.00010, +0.00011]; v1 direct −0.00007; v2 debate −0.00007; v2 direct −0.00008 (R² in Table 1).
- Without LEAN and |LEAN|: t 3.59 (v1), 3.02 (v2). Strict E13 replication: t 1.11, p 0.265.
- Conclusion unchanged: no predictive power, and the apparent signal without sentiment controls is still there. Full robustness table in Appendix C.

[GUIDE] M2, noise-corrected upper bound (rules pre-specified 2026-10-28 in `topic/2026-10-28-upper-bound-prespec.md`; results/upper_bound.txt). Why: after the E15 null the TA asked whether noisy readings could have hidden an effect. Not a new hypothesis test, because E15's result had been seen. Data: E15's 6,285 days; reliability from the two independent single-order readings, seed 0 vs seed 2 (debate bull first, direct oldest first), on 6,282 days, and on the 4,189 days with ≥ 300 tweets (sample overlap ≤ 10%); E11's AF by split halves as a secondary. No new model calls.

[GUIDE] M2 procedure:
- ΔR²_obs: regress y and X on the controls Z (with ticker FE), take residuals e_y and e_x, ΔR²_obs = (e_y·e_x)² / (e_x·e_x) / SST, which equals R²(Z + X) − R²(Z).
- r₁: the Pearson correlation between the two readings after each is made abnormal and residualised on the same Z. r = r₁ for v1; r = 3r₁/(1 + 2r₁) for v2; r = 2r_half/(1 + r_half) for E11 (Spearman–Brown).
- Correction: ΔR²_true = ΔR²_obs / r (classical measurement error: noise multiplies the partial correlation by √r, so ΔR² by r).
- Upper bound: one-sided 95th percentile of ΔR²_true over 2,000 block-bootstrap draws of trading days (all 5 stocks of a day together, 1,257 days per draw, seed 0), recomputing both ΔR²_obs and r in each draw. If r ≤ 0.05 in a draw, ΔR²_true = ∞; if more than 5% of draws do that, the bound is "not identifiable". The reported bound is the larger of the "all days" and "≥ 300 tweets" versions.
- Yardstick: the ΔR² of log VIX and of log(1 + tweets) when added last to the same regression.
- Read-all decision rule (changed on 10-28 before the run, because the original threshold of 0.0007 said "worth doing" even on shuffled data): run "read every tweet" only if a permutation test (1,000 within-ticker shuffles of y, seeds 1–1,000, one-sided p = (1 + #{shuffled ≥ observed}) / 1,001) gives p < 0.05.
- Shuffled-y check first (results/upper_bound_SHUFFLED.txt).

[GUIDE] M2 results:
- Main (E15 debate v1): ΔR²_obs 0.00027 [0.00000, 0.00114]; r₁ 0.130 [0.103, 0.158] on 6,282 days, 0.116 [0.083, 0.150] on 4,189 days; ΔR²_true 0.00208 and 0.00234; upper bound 0.00773 and 0.00879 → reported 0.00879 (lines 8–11). Shuffled y: ΔR²_obs 0.00023, ΔR²_true 0.00178 and 0.00200, bound 0.00953.
- Secondary bounds: debate v2 not identifiable (8.6% of draws with r ≤ 0.05 on the ≥ 300 days); direct v1 0.00448; direct v2 0.00103; E11 AF_debate not identifiable (9.8%); E11 AF_single 0.03705 (split-half r 0.239, very wide) (lines 13–39).
- Yardstick (v1): log VIX 0.01156; log(1 + tweets) 0.00014 (line 42).
- Reading more samples (observable ΔR² = bound × r_m): m = 1, r_m 0.130, ≤ 0.00115; m = 3, 0.310, ≤ 0.00273; m = 10, 0.600, ≤ 0.00528; m = 13 (402/30, about all of a day's tweets), 0.661, ≤ 0.00581; m = ∞, ≤ 0.00879 (lines 47–51).
- Permutation: null 50th/95th/99th percentiles 0.00005 / 0.00045 / 0.00083; one-sided p 0.122 → the read-all experiment was dropped (lines 54–55).
- Why the reliability is so low (upper-bound pre-spec, change log): one debate reading's r₁ is 0.227 with nothing removed, 0.210 after the market controls, 0.130 after all v1 controls including LEAN, 0.052 under the v2 controls.
- Meaning: even noise-free, debate SPLIT explains at most about 0.9% of next-day volatility beyond sentiment and volatility history, less than VIX's marginal 1.16%; the real bound is about the same as the shuffled one. By the pre-spec (§6.2) 0.0088 counts as "not small", so strictly the E15 null cannot fully rule out "the measure is too noisy"; the bound is wide because little of SPLIT is stable once sentiment is removed. It corrects sampling noise only, not systematic model bias.

### 6.2 RQ1: Does Debate Measure Disagreement Better?

[GUIDE] Lead with the answer: it depends on the dataset, it costs more, and the human comparison is inconclusive.

Table 2. Stability across independent 30-tweet samples (Spearman across days) and cost.

| | Debate | Direct | Self-debate | Self-critique |
|---|---|---|---|---|
| equinxx, 100 days, 1 vs 1 sample | 0.63 | 0.54 | – | – |
| equinxx, 100 days, 3 vs 3 samples | 0.83 | 0.66 | – | – |
| Top Companies, 6,282 days, 1 vs 1 | 0.53 | 0.70 | – | – |
| Top Companies, 200 days, 1 vs 1 | 0.52 | 0.79 | 0.35 | 0.35 |
| Top Companies, 200 days, 3 vs 3 | 0.71 | 0.89 | 0.58 | 0.60 |
| Tokens per SPLIT and LEAN reading | 6,300 | 2,770 | 1,718 | 4,400 |

[GUIDE] Other numbers for this section:
- Human ratings (40 days, 3 raters): the raters agreed poorly (ICC(2,3) 0.35, below 0.50), so by the pre-set rule no method is declared closer to humans. Descriptively, MAE to the raters' mean: debate 0.203, direct 0.309, self-debate 0.181; Spearman 0.55, −0.20, 0.47. The debate's lead comes from the 20 days chosen because the two methods disagreed most; on the 20 random days direct is closer (MAE about 0.15 vs 0.21). Without TSLA only 3 of the chosen days remain, so that comparison is not possible.
- Counting tweets vs reading the day (same 37 days): counting bullish and bearish tweets correlates 0.01 to 0.04 with the raters; only 148 of 1,200 tweets (12%) take a side, a median of 3 per day. The debate judge reading the whole day: 0.68.
- Tweet labels vs 5 annotators (100 tweets): both methods are within the human range; population-weighted direction accuracy 95% (single call) and 94% (debate); where the two disagree, humans side with the single call 11 times and the debate 4 times (permutation p 0.632, cannot tell). Without TSLA (46 tweets): 3 vs 4 of the 7 opposite cases, permutation p 0.426, cannot tell.
- Day ratings without TSLA (16 days): Spearman with the raters' mean debate 0.82, direct 0.22 (descriptive).
- Self-critique (the instructor's question): folding the debate into one prompt is the cheapest arm (27% of the debate's tokens) and keeps most of its pattern of rating one-sided days as not divided, but it is the least stable (0.35). Asking the model to critique its own first answer changed 99% of answers in no consistent direction and only added noise.
- Ablation of the debate's parts: Appendix A.

[GUIDE] Where the Table 2 rows come from: equinxx rows = M1 on the E14 days, one order per sample (results/cost_reliability.txt lines 21–27); Top Companies 6,282 days = M1, seed 0 vs 2, same order (lines 8–9); Top Companies 200 days = E17 on the E16 days, seed 0 vs 2 and {0,2,3} vs {4,5,6} (results/e17_qwen2.5-14b-instruct-q4_K_M.txt lines 9–22; 198 days because self-debate failed to parse on 2 samples); tokens = E17 section 3 (prompt + completion for one SPLIT and one LEAN reading; debate 4 calls, direct 2, self-debate 1, self-critique 3 including the 2 direct calls it revises). Note the cost ratio in the text: debate costs 3.3 times the direct question for one SPLIT reading (4,621 vs 1,382 tokens, cost_reliability.txt line 5) and 2.3 times for SPLIT and LEAN together (6,300 vs 2,770).

[GUIDE] E12, human labels for single tweets (interpretation pre-registered 2026-11-09, run once 2026-11-10; results/rq1.txt lines 3–33). Data:
- Drawn from the voided first full run (equinxx, 24,421 tweets, at most 50 per stock-day, 856 stock-days), stratified into four strata (`code/carc/e12_make_sheet.py`):

| Stratum | Drawn | In the population | Of which TSLA | Definition |
|---|---:|---:|---:|---|
| differ: opposite directions | 25 | 118 | 14 | stance tweet, single call and debate point opposite ways |
| differ: one side tied | 15 | 73 | 7 | one method gives exactly 0.5 (debate 12, single call 3) |
| agree | 40 | 5,195 | 23 | stance tweet, same direction |
| no stance | 20 | 19,035 | 10 | model says no stance |

[GUIDE] E12 setup:
- The differ strata are deliberately oversampled (only there can the debate beat the single call); scoring weights strata back to the population. 54 of the 100 tweets are TSLA.
- Within a stratum, tickers get proportional shares (at least 1 each), `random_state = 0`, trimmed or topped up at random with the same seed; final order shuffled (seed 1). Sheets generated 2026-10-21.
- 5 annotators, each labelled all 100 independently: bullish, bearish or no view; no discussion, no AI tools, about 10–15 seconds per tweet; the sheet shows only the ticker and the tweet, not the model scores or strata.
- No new model calls: the comparison uses the first full run's stance flag, single-call c and debate c (average of the two judge orders).
- Rater agreement: Fleiss κ ≈ 0.34, pairwise κ 0.27–0.44; 91 of 100 tweets have a majority of at least 3, 30 are unanimous, 9 are 2-2-1 ties (computed when the sheets were checked, before any model comparison; rq1 pre-spec §0).

[GUIDE] E12 results:
- Main comparison: of the 25 opposite tweets, 6 have a human "no view" majority and 4 no majority; on the remaining 15 the single call is right 11 times (73%), the debate 4 (27%); sign test p 0.118, permutation p 0.632 → cannot tell (line 5).
- Ceiling, direction accuracy against the other annotators' majority: agree stratum annotators 91%–97% (mean 95%), single 96%, debate 96%; differ stratum annotators 75%–93% (mean 89%), single 73%, debate 42%; weighted annotators 91%–96% (mean 95%), single 95%, debate 94% (lines 7–9).
- Stance filter: the model's stance flag agrees with the human majority on 73% of 91 tweets (model view and human none 12; model none and human view 13) (line 10).
- Against the 5-annotator majority (ties left out): agree single 94%, debate 94%; differ single 76%, debate 35%; weighted single 94%, debate 92%. Under the old tie-as-wrong convention: single 93.6%, debate 92.0% (lines 11–12).
- The 15 one-side-tied tweets: human majority bullish 5, bearish 3, no view 3, none 4 (line 13).
- Per-tweet uncertainty d = 1 − |2c − 1| vs human disagreement human_d = 1 − |2·bull votes/(bull + bear votes) − 1| (at least 2 annotators giving a side): Spearman 0.24 (single, p 0.021, n 93) and 0.24 (debate, p 0.033, n 77) (lines 14–15).
- Without TSLA and leave-one-out in Appendix C.
- Meaning: both methods are within the human range overall, and model uncertainty tracks human disagreement weakly. Which is better when they disagree cannot be told: 15 items need about 75% vs 25% to be detectable, and the permutation p of 0.632 says the single call's lead comes from both it and the humans leaning bullish. On the differ stratum the debate (42%) is below every annotator (lowest 75%), descriptive only.

[GUIDE] E14, choosing v2 by averaging samples (pre-registered rule, `topic/2026-10-21-e14-prespec.md` §3; results/e14_qwen2.5-14b-instruct-q4_K_M.txt; no prices read). Data:
- The 100 E13 retest days (TSLA 77, AAPL 13, META 4, AMZN 3, NIO 3; median 93 tweets per day; 44 days with ≥ 100).
- 6 samples of 30 per day: seeds 0 and 1 are the existing E13 records; seeds 2–5 are new, each `g.sample(30, random_state=seed)` sorted by time. At build time seeds 0 and 1 were redrawn for the first 5 days and had to match E13 tweet for tweet. Input `e14_days.jsonl` 400 samples, SHA-256 `3412a593…e24b55`.
- Seed-to-order table: seeds 2 and 4 bull first and oldest first; seeds 3 and 5 bear first and newest first. One order per extra sample was chosen because E13's order agreement (0.88 and 0.83) was much higher than its sample agreement (0.58), so calls are better spent on new samples.

[GUIDE] E14 procedure: sets A = {0}, {0,2}, {0,2,3} and B = {1}, {1,4}, {1,4,5} (disjoint, same order structure); A–B Spearman with 2,000-draw day bootstrap (`default_rng(0)`); rule in Section 5.3. Reference only (not the rule): Spearman–Brown with ρ₁ = 0.58 predicts about 0.73 for m = 2 and 0.81 for m = 3. Also asked STANCE on the seed 0 and seed 1 samples, and ran the full v1 with the 7B model (`qwen2.5:7b-instruct-q8_0`) on the same 200 v1 samples (Appendix A.7).

| A–B retest (all 100 days) | m = 1 | m = 2 | m = 3 | m = 3, 44 days with ≥ 100 tweets |
|---|---|---|---|---|
| Debate SPLIT (rule) | 0.58 [0.41, 0.72] | 0.74 [0.62, 0.82] | 0.83 [0.75, 0.88] | 0.85 [0.73, 0.91] |
| Direct SPLIT | 0.63 [0.48, 0.75] | 0.66 [0.51, 0.79] | 0.68 [0.52, 0.80] | 0.61 [0.29, 0.82] |
| Debate LEAN | 0.71 [0.58, 0.80] | 0.81 [0.72, 0.87] | 0.89 [0.83, 0.93] | 0.91 [0.83, 0.94] |
| Direct LEAN | 0.72 [0.58, 0.82] | 0.81 [0.70, 0.88] | 0.90 [0.83, 0.93] | 0.84 [0.71, 0.91] |
| STANCE | 0.51 [0.34, 0.65] | 0.65 [0.51, 0.76] | 0.71 [0.58, 0.80] | 0.64 [0.41, 0.79] |

[GUIDE] E14 more results and meaning:
- Rule: m = 2 gives 0.74 on both sets of days and fails; m = 3 passes → v2 uses m = 3 (line 20). On the 44 busy days m = 1 and m = 2 debate retests are 0.48 [0.19, 0.69] and 0.74 [0.57, 0.84].
- One order instead of two (seed 0 vs 1): debate SPLIT 0.63 (two orders 0.58), direct 0.54 (two orders 0.63) (line 23).
- STANCE: vs debate SPLIT −0.12 (m = 1) and −0.16 (m = 3); vs |LEAN| 0.28 and 0.34; median 0.40 and 0.41, range 0.30–0.83 (lines 24–25). Parse failures 0 of 600 for every measure (rule: reword if above 2%).
- Meaning: averaging samples helps the debate a lot (0.58 → 0.83) and the direct question hardly at all (0.63 → 0.68), because the direct question is also unstable on the same tweets. v2 was frozen by rule without reading any volatility. It does not generalise: on Top Companies the direct question is more stable (Table 2). Measured cost of an extra sample, 5.6 seconds, gave the E15 time estimate of about 30 hours.

[GUIDE] H2c, human ratings of stock-days (interpretation pre-registered 2026-11-09, run once 2026-11-10; MAE comparison added 2026-11-18 as exploratory; results/rq1.txt lines 35–48). Data:
- 40 Top Companies stock-days, all with more than 30 tweets, chosen from the model measurements only (no prices): 20 differ days = the 20 largest gaps |debate SPLIT_v2 − direct SPLIT_v2| in E15 (ties broken with `default_rng(0)`; median gap 0.58; TSLA 17, AAPL 2, AMZN 1; gaps 0.533–0.733), and 20 random days from the rest (`random_state=0`; median gap 0.10; TSLA 7, AMZN 5, AAPL 3, MSFT 3, GOOGL 2; gaps 0.003–0.300). All 40: TSLA 24, AMZN 6, AAPL 5, MSFT 3, GOOGL 2.
- Raters read the seed-0 30-tweet sample (what model v1 read), oldest first; day order shuffled (`sample(frac=1, random_state=0)`). 3 raters, independent, no price lookup, no AI tools, about 4–5 minutes per day (about 3 hours in all). Each day gets three 0–100 integers, Divided (= SPLIT), Lean (= LEAN), Share (= STANCE), worded like the model questions; only Divided is analysed. No model scores or strata on the sheet. Missing ratings: 0.
- Model readings compared (no new calls): debate = seed 0, judge SPLIT with bull case first (3 calls); direct = seed 0, tweets oldest first (1 call); v2 supplement = mean of seed 0 (two orders), 2 and 3.

[GUIDE] H2c results:
- Agreement: ICC(2,1) 0.15, ICC(2,3) 0.35 → below 0.50, no method verdict; pairwise rater Spearman 0.35, 0.22, −0.05 (line 37).
- Main comparison (not read because of the gate): mean |debate − human| − |direct − human| = −0.268 [−0.405, −0.112], permutation p 0.013, debate closer on 15 of 20 days. v2 supplement −0.324 [−0.463, −0.159], permutation p 0.017, 18 of 20 days (lines 38–39).
- Leave one rater out: permutation p 0.116, 0.003 and 0.070 → the result depends on which rater is dropped (lines 46–48; details in Appendix C).
- Spearman with the 3-rater mean, all 40 days: debate 0.55, direct −0.20 (line 41); 20 random days: debate 0.43, direct 0.40 (line 40). Without TSLA: the differ stratum keeps 3 days, no comparison; all 16 days debate 0.82, direct 0.22 (lines 43–44).
- MAE to the 3-rater mean (results/explore_1118b.txt lines 18–43): all 40 days debate 0.203, direct 0.309 (rater-to-rater MAE 0.266, 0.284, 0.372); differ 20 debate 0.195, direct 0.463 (raters 0.267, 0.193, 0.305); random 20 debate 0.212, direct 0.156 (raters 0.265, 0.375, 0.440).
- Shuffled-label check (200 runs; one real sheet plus two noisy fake raters): main comparison alone 29.5%, permutation alone 3.5%, both 2.0% (rq1_SHUFFLED.txt line 53).
- Meaning: the raters themselves disagree about how divided a day is (ICC(2,3) 0.35), which is a finding: day-level "disagreement" is hard to rate even for people, the same thing the model's low retest shows. The numbers lean toward the debate (0.55 vs −0.20; MAE 0.203 vs 0.309), but by the rule fixed in advance there is no verdict, and dropping one rater removes significance. The debate's lead is on the differ days, almost all strongly bearish TSLA days of 2018–2019; on the random days the direct question has the lower MAE.

[GUIDE] M1, cost, reliability and error analysis (exploratory, 2026-10-23; results/cost_reliability.txt; `topic/2026-10-23-measurement-cost-and-errors.md`). No new calls; uses E13, E14 and E15 outputs and Ollama's token counts.
- Cost per call (E15 v1 records): bull case 1,493, bear case 1,477, judge 1,650, direct question 1,382 tokens; one debate SPLIT reading 4,621 tokens (3 calls) vs 1,382 (1 call) → 3.3 times (lines 4–5).
- equinxx, E14 days, one order per sample (lines 21–27): debate m = 1, 3 calls, 4,621 tokens, 0.63 [0.48, 0.74]; m = 2, 6 calls, 9,241 tokens, 0.76 [0.65, 0.84]; m = 3, 9 calls, 13,862 tokens, 0.83 [0.76, 0.88]; direct m = 1, 1 call, 1,382 tokens, 0.54 [0.35, 0.68]; m = 2, 2, 2,765, 0.61 [0.44, 0.75]; m = 3, 3, 4,147, 0.66 [0.49, 0.79]. At equal cost (3 calls) debate m = 1 0.63 vs direct m = 3 0.66.
- Top Companies, 6,282 days, one sample each, same order (lines 8–17): pooled debate bull first 0.53 [0.51, 0.55], bear first 0.44 [0.42, 0.46]; direct oldest first 0.70 [0.68, 0.71], newest first 0.69 [0.68, 0.71]. Within ticker (demeaned): debate 0.30 and 0.27, direct 0.43 and 0.43. Abnormal, as in the regressions: debate 0.24 and 0.21, direct 0.33 and 0.32. Per ticker (debate / direct): AAPL 0.34/0.39, AMZN 0.37/0.40, GOOGL 0.30/0.38, MSFT 0.47/0.46, TSLA 0.21/0.56. Same sample, two orders: debate 0.88, direct 0.87. Debate vs direct on the same sample and order 0.74.
- Spearman–Brown from the abnormal single-sample debate retest 0.24 gives about 0.49 for three samples; the E15 power analysis had assumed 0.58 and 0.83 (line 16).
- Error analysis of the 20 differ days (read by the AI assistant, not checked by a person, so describe as an observation only): all are strongly bearish days, 17 TSLA (mostly 2018–2019); debate SPLIT 0.08–0.27, direct 0.70–0.82; example TSLA 2018-04-17, debate 0.05, direct 0.85.
- Meaning: "the debate is more stable" holds only on equinxx and only at about three times the cost; at equal cost it is a tie; on Top Companies the direct question is both more stable and cheaper. Instability comes from which 30 tweets are drawn (order swaps give 0.88 and 0.87). The reliability of the abnormal SPLIT used in the regressions is only 0.24, so the early power estimates were optimistic.

[GUIDE] X3, extra runs on 2026-11-18 (exploratory, after all pre-registered tests; carc/extra_1118_run.py, results/explore_1118b.txt). Data and setup:
- Part A: the 1,200 tweets the H2c raters read (40 days × the seed-0 30 tweets), scored with the E11 tweet-level pipeline (same prompts and decoding, num_ctx 2048, 4 workers): stance + single call for all, then for the 148 stance tweets 3 personas, bull and bear arguments, the judge in both orders, and 3 independent samples of the single-call question at temperature 1.0 with seeds 1, 2, 3.
- Part B: the 200 E16 days (40 H2c days + 160 others; all > 30 tweets, at least 75), 3 new 30-tweet samples per day with seeds 4, 5, 6 (600 samples, same function as E15, without replacement within a sample, independent across seeds), scored with the v2 7-call recipe (num_ctx 4096, 2 workers); seeds 4 and 6 bull first / oldest first, seed 5 bear first / newest first. With E15's seeds 0, 2, 3 this gives 6 samples per day. At build time seeds 0 and 2 were redrawn for the first 10 days and had to match E15 exactly. Hashes: tweet-level runs `820424400d4ab5bd`; samples carry the v2 hash `172f1d919fb472bb`.
- Analysis: for part A, daily AF per arm (only c ≠ 0.5 stance tweets) and the within-tweet spread (SD of the 3 personas or 3 samples, averaged per day), MAE to each rater, Spearman to the 3-rater mean; for part B, {0,2,3} mean vs {4,5,6} mean across 200 days, plus the mean of the 9 single-sample cross pairs; 2,000-draw day bootstrap (seed 0 for intervals, seed 1 for the paired difference).

[GUIDE] X3 results:
- Part A (lines 4–20, 46): 148 of 1,200 tweets take a side (12%); per day median 3, range 0–13; 2 days with none. Bullish share 81–84%. Personas and the 3 samples agree with the single call on 100% of stance tweets, the tweet-level debate on 95%, so the first three give identical daily AF. Days with AF > 0: 15, 15, 18, 15.
- All 40 days: AF single/persona/sample MAE 0.401, ρ 0.04 (n 38); AF tweet-level debate MAE 0.425, ρ 0.04 (n 37); spread of 3 personas MAE 0.363, ρ 0.15; spread of 3 samples 0.354, 0.13; day-level debate SPLIT 0.203, 0.55; day-level direct SPLIT 0.309, −0.20; human vs human MAE 0.266, 0.284, 0.372, ρ 0.35, 0.22, −0.05.
- Same 37 days where every tweet-level AF is defined: ρ with the 3-rater mean, single 0.01, personas 0.01, tweet-level debate 0.04, 3 samples 0.01, spread 0.13 and 0.11, day-level debate SPLIT 0.68, day-level direct −0.17.
- Part B (lines 53–57): 1 vs 1 (mean of 9 pairs) debate 0.51, direct 0.79; 3 vs 3 debate 0.71 [0.62, 0.78], direct 0.89 [0.85, 0.93]; Spearman–Brown predictions 0.76 and 0.92; parse failures 0; difference −0.19 [−0.28, −0.10]. Tokens per SPLIT reading on this subset: debate 4,653, direct 1,391 (3.3 times); equal cost: debate 1 vs 1 = 0.51 vs direct 3 vs 3 = 0.89.
- Meaning: counting bulls and bears is unrelated to how divided the raters found the day (ρ about 0.04), because a day has a median of 3 stance tweets and nearly all are bullish; only a judge reading the whole day relates to the raters (0.55, 0.68 on the 37 days). On Top Companies more samples do not let the debate catch up. Exploratory; raters agree poorly.

[GUIDE] E17, the instructor's self-critique question (design frozen 2026-11-23, hash `b30aefd76bc230f6`; `topic/2026-11-23-final-additions-prespec.md` §A; results/e17_qwen2.5-14b-instruct-q4_K_M.txt). Data:
- The 200 E16 Top Companies days (including the 40 H2c days), 6 already scored samples per day: seed 0 (E15 v1/E16, the tweets the raters read, oldest first), seed 2 (oldest first), seed 3 (newest first), seeds 4, 5, 6 (X3; oldest, newest, oldest). Each sample keeps the tweet order its direct reading used, so self-critique sees tweets in the order of its own first answer.
- 200 × 6 × 2 arms = 2,400 calls; seeds 0 and 2 first, then 3–6. Input `e17_days.jsonl`, 1,200 samples, SHA-256 `2b8efc66…a28599`, checked tweet by tweet against E15 and E16 at build time.
- Pipeline check first with random fake answers (`--fake`): existing arms reproduced their reported values (seed 0 vs 2: debate 0.52, direct 0.79; 3 vs 3: 0.71, 0.89; H2c debate MAE 0.203, ρ 0.55, direct 0.309, −0.19), fake arms near 0.
- Pre-set reading: self-debate at least as stable as direct and lower SPLIT on concession → "one call gets the debate's effect"; unstable or no concession → "the effect needs separate calls"; self-critique barely changes answers → "self-critique does nothing here". No volatility regression (all measures already fail to predict, and the full run would take about 10 hours).

[GUIDE] E17 results:
- Parsing: self-debate 2 of 1,200 samples hit the 450-token cap and gave no numbers (median completion 158 tokens), so 198 days are compared; self-critique 0 failures (median completion 93) (lines 4–6).
- SPLIT seed 0 vs 2: debate 0.52 [0.40, 0.63], direct 0.79 [0.72, 0.85], self-debate 0.35 [0.22, 0.48], self-critique 0.35 [0.22, 0.47]. Paired differences: self-debate − debate −0.17 [−0.32, −0.02]; self-debate − direct −0.43 [−0.58, −0.29]; self-critique − direct −0.44 [−0.56, −0.32]; self-critique − debate −0.17 [−0.33, −0.01] → both new arms lower (lines 9–17).
- SPLIT 3 vs 3: 0.71 [0.62, 0.78], 0.89 [0.84, 0.92], 0.58 [0.47, 0.68], 0.60 [0.49, 0.69]; differences −0.13 [−0.23, −0.03], −0.31 [−0.43, −0.20], −0.30 [−0.40, −0.21], and self-critique − debate −0.11 [−0.24, +0.01] → cannot tell (lines 18–26).
- LEAN seed 0 vs 2: 0.73, 0.73, 0.59, 0.59; LEAN 3 vs 3: 0.85, 0.87, 0.76, 0.73; all differences of the new arms negative with intervals excluding 0 (lines 27–44).
- Tokens per SPLIT + LEAN reading: debate 6,300 (4 calls, 2.3 times direct), direct 2,770 (2 calls), self-debate 1,718 (1 call, 0.6 times), self-critique 4,400 (3 calls, 1.6 times) (lines 47–50). Self-debate is about 27% of the debate's cost and 62% of the direct question's.
- Agreement between arms (seed 0, Spearman): self-debate vs debate 0.56, vs direct 0.45; self-critique vs direct 0.52, vs debate 0.34; debate vs direct 0.58. Self-critique changed SPLIT on 99% of 1,200 samples, mean change −0.020, mean |change| 0.156, lowered 57%, raised 42%. Mean SPLIT: debate 0.300, direct 0.432, self-debate 0.476, self-critique 0.412 (lines 53–59).
- Concession (CONCEDE regex): debate concedes on 65% of 1,198 samples (SPLIT 0.224 vs 0.443); self-debate on 4% (0.262 vs 0.484) (lines 62–63). A looser regex, computed after the results to check for missed concessions, finds 8% for self-debate (prespec §A.7, descriptive).
- One-sidedness (prespec §A.7 table): SPLIT vs |LEAN| debate −0.32, direct +0.09, self-debate −0.30, self-critique +0.08; mean SPLIT on strongly bearish days 0.25, 0.77, 0.44, 0.52.
- H2c days, descriptive only (lines 66–69): all 40 (n 39) MAE / ρ debate 0.206 / 0.55, direct 0.308 / −0.19, self-debate 0.181 / 0.47, self-critique 0.203 / 0.17; differ 20: 0.195 / 0.64, 0.463 / −0.05, 0.227 / 0.32, 0.247 / 0.14; random 20 (n 19): 0.218 / 0.40, 0.145 / 0.47, 0.132 / 0.55, 0.156 / 0.28; without TSLA (n 16): 0.155 / 0.82, 0.173 / 0.22, 0.170 / 0.38, 0.188 / −0.12.
- Meaning: folding the debate into one call is the cheapest arm and keeps most of the debate's "one-sided day = not divided" pattern (−0.30 vs −0.32), and it is closest to the raters on 40 days, but it is the least stable, so it replaces neither the separate-call debate nor the direct question. In one call the model almost always finds a tweet or two for each side instead of conceding. Self-critique changes nearly every answer in no consistent direction and does not pick up the debate's pattern (+0.08, like direct): it only adds noise.

### 6.3 What the Debate Changes

[GUIDE] The instructor asked what signals the debate "cleans up". Numbers:
- On one-sided days the weaker side concedes that the tweets give it little or no support, and the judge rates the day as not divided: on strongly bearish days SPLIT is 0.34 with debate and 0.73 direct; the bull side concedes on 84% of those days.
- Debate SPLIT follows concession and one-sidedness (−0.11 to −0.15 when a side concedes; −0.064 per standard deviation of |LEAN|); direct SPLIT barely does (−0.02 to −0.04; +0.003).
- Human raters behave like the debate: their disagreement rating correlates −0.46 with |LEAN|.
- Debate scores pile up at the low end: of the 12,570 debate readings on Top Companies (6,285 days × 2 orders), 61.4% fall between 5 and 20 (most common values 20, 15, 10) and 23.6% between 60 and 75; of the direct readings only 16.7% fall between 5 and 20 (most common values 30, 20, 40), with 23.0% between 60 and 75 (recomputed 2026-11-23 from the E15 v1 outputs, code/carc/results/2026-10-21-e15-qwen2.5-14b-instruct-q4_K_M/v1.jsonl).
- The cost: concession is close to a yes-or-no decision that flips between two tweet samples on 39% of days; on those days debate stability drops to 0.38 (0.60 when it does not flip), while direct stays at 0.67 to 0.72.

So the debate does not remove noise; it changes what "divided" means to "do both sides find support in the tweets". Possible figure: mean SPLIT by the day's lean (five bins) for debate, direct and self-debate.

[GUIDE] Data and method (exploratory, descriptive; `code/analysis/explore_1123.py`, results/explore_1123.txt; written and run 2026-11-23): E15 outputs on all 6,285 Top Companies days, v1 seed 0, SPLIT and LEAN = mean of the two orders, LEAN on −1…+1; no new model calls and no prices. Part of these outputs had been seen in M1, so this is not a new test. Concession = the CONCEDE regex in carc/e13_pilot_check.py line 21 (matches "few", "none", "no (clear/real/…) support or evidence", "does not support", "insufficient", …) applied to each side's argument.

[GUIDE] B1, by the day's lean (direct LEAN) (lines 4–10):

| Day's lean | Days | Debate SPLIT | Direct SPLIT | Difference | Bull side concedes | Bear side concedes |
|---|---:|---:|---:|---:|---:|---:|
| Strong bear (< −0.5) | 200 | 0.34 | 0.73 | −0.39 | 0.84 | 0.01 |
| Bear (−0.5 to −0.2) | 599 | 0.47 | 0.61 | −0.14 | 0.62 | 0.03 |
| Neutral (abs ≤ 0.2) | 2,869 | 0.38 | 0.42 | −0.03 | 0.17 | 0.43 |
| Bull (0.2 to 0.5) | 2,476 | 0.21 | 0.34 | −0.13 | 0.01 | 0.72 |
| Strong bull (> 0.5) | 141 | 0.10 | 0.30 | −0.20 | 0.01 | 0.70 |

[GUIDE] B2, by STANCE (lines 12–17): STANCE ≤ 0.15, 1,372 days, debate 0.17, direct 0.27 (−0.09); 0.15–0.30, 1,498 days, 0.30 vs 0.38 (−0.08); 0.30–0.45, 3,030 days, 0.37 vs 0.46 (−0.09); above 0.45, 385 days, 0.42 vs 0.65 (−0.24). On days where few tweets take a side, the debate's SPLIT is closer to the definition's 0, but the direct question falls too and the gap (about 0.09) is the same as elsewhere.

[GUIDE] B3, what each SPLIT tracks (OLS with ticker fixed effects, predictors standardised; lines 19–23):
- Debate SPLIT (R² beyond ticker 0.44): LEAN direction −0.046, |LEAN| −0.064, STANCE +0.056, bull concedes −0.114, bear concedes −0.150.
- Direct SPLIT (R² 0.52): −0.063, +0.003, +0.058, −0.018, −0.035.
- Debate − direct (R² 0.31): +0.017, −0.067, −0.001, −0.096, −0.115.

[GUIDE] B4, where the debate loses stability (seed 0 vs seed 2, one order each; lines 25–35):
- All 6,282 days: debate 0.53 [0.51, 0.55], direct 0.70 [0.68, 0.71]; mean |Δ| 0.160 vs 0.085.
- Concession status differs between the two samples on 39% of days. Same status (3,812 days): debate 0.60 [0.58, 0.62], direct 0.72 [0.70, 0.73]. Status flips (2,470 days): debate 0.38 [0.35, 0.42], direct 0.67 [0.64, 0.69]; mean |Δ| 0.222 vs 0.094.
- By STANCE tercile (2,094 days each): low 0.35 vs 0.38, mid 0.39 vs 0.48, high 0.46 vs 0.69. By |LEAN| tercile: low 0.48 vs 0.68, mid 0.53 vs 0.70, high 0.52 vs 0.71.

[GUIDE] B5, what the raters' Divided tracks on the 40 H2c days (3-rater mean, Spearman, descriptive, ICC 0.35; SPLIT = the single order used in the pre-registered H2c comparison; lines 37–44): vs STANCE −0.21; vs |LEAN| (direct) −0.46; vs LEAN +0.16; vs debate SPLIT +0.55; vs direct SPLIT −0.19. Raters' Divided averages 0.34 on the 29 days where a debate side concedes and 0.43 on the 11 where none does.

[GUIDE] Source note: the score-distribution figures above were recomputed on 2026-11-23 from the saved E15 v1 outputs; the earlier M1 note (61% and 22%) had no saved script.

[GUIDE] Meaning: the debate does not reduce noise; it redefines "divided" as "both sides find support in the tweets". That matches the raters, who also rate one-sided days as not divided, but concession is a near-binary decision that flips with the tweet sample on 39% of days, which is why the debate is less stable on Top Companies. The ablation (Appendix A.8) agrees: one side's case works as well as both, and the judge reading only the cases reacts most strongly to a concession.

## 7 Discussion

[GUIDE] 0.75 page. Why the results look this way, and whether each hypothesis held.
- Why RQ2 is null: in these retail crowds disagreement mostly means bearish voices appearing in a bullish crowd, so it moves with sentiment; after the controls, 64% of SPLIT's variance remains, but only 13% of it is stable across samples.
- Why RQ1 depends on the dataset: equinxx has few tweets per day and samples overlap by 37%; on Top Companies (hundreds of tweets per day, 8% overlap) concession flips dominate.
- H1 not supported (two datasets); H2 not supported; H3 supported on equinxx only and reversed on Top Companies; H4 not testable (raters disagreed).
- What we discovered: how the measurement is defined matters more than adding agents (reading the whole day beats counting tweets; the debate redefines "divided").

[GUIDE] Supporting facts for the discussion:
- Three times the same pattern: E11 tweet-level AF t 2.10–2.62 alone, 0.70–1.72 with B; E13 SPLIT t 1.97 without LEAN, 1.08 with it; E15 t 4.18 and 2.69 without LEAN and |LEAN|, Holm p 0.127 and 0.729 with them; without TSLA t 3.59 and 3.02 vs Holm p 0.469 and 0.756.
- The bearish-voice reading: on equinxx 92.5% of stance tweets are bullish and log(1 + bearish stance tweets) gives about the same t as AF (2.16–2.47 for the LLM arms); SPLIT and |LEAN| correlate −0.49 (E13) and −0.83 on the E14 days; on Top Companies −0.41.
- "13% stable": r₁ 0.130 for the abnormal debate reading after all controls (M2); 0.24 before LEAN is removed (M1).
- Overlap: on equinxx's low-overlap days the direct question's 3 vs 3 stability drops from 0.66 to 0.55 while the debate stays at 0.84, so overlap flattered the direct arm, not the debate (Appendix A.11). Top Companies overlap 8%, so its numbers are close to truly independent samples.
- Position bias is small (order swaps 0.83–0.97) and averaged out; the noise is in which tweets are sampled (same sample new order 0.88, new sample 0.53) (Appendix A.12).
- Equal cost: equinxx debate m = 1 0.63 vs direct m = 3 0.66; Top Companies debate 1 vs 1 0.51 vs direct 3 vs 3 0.89.
- Model size: the 7B model's debate SPLIT correlates −0.25 with the 14B model's on the same samples and does not react to concessions (Appendix A.7), so SPLIT needs a capable judge.
- The upper bound (0.0088) is below VIX's marginal 0.0116 and equal to the shuffled-y bound; the read-all permutation p was 0.122.

## 8 Limitations

[GUIDE] One model validated (14B; 7B could not do the SPLIT judgment); 30-tweet samples; Parkinson volatility misses overnight gaps; the human raters are team members and agreed poorly; equinxx is TSLA-heavy; Top Companies covers 2015–2019 only.

[GUIDE] More limitations with numbers:
- One model family, one quantisation (Qwen2.5-14B-Instruct Q4_K_M); the 7B check (Appendix A.7) shows SPLIT depends on model ability.
- Human data are small: E12 100 tweets (54 TSLA), Fleiss κ ≈ 0.34; H2c 40 days, 20 of them chosen for maximum disagreement and 17 of those TSLA; ICC(2,3) 0.35; without TSLA the H2c main comparison cannot be made (3 differ days).
- The argument audits (Appendix A.3) and the M1 error analysis were judged by the AI assistant and not re-checked by a person.
- Design order: the E11 redesign came after the first main test's test set had been seen (Appendix A.5); E13 was designed after E11; M2 came after E15's result. Each is pre-specified but not blind to all earlier results; say so.
- Measurement reliability of the abnormal SPLIT used in the regressions is low (0.24 one debate sample; r₁ 0.130 after controls), so power analyses that assumed 0.58 and 0.83 were optimistic; corrected minimum detectable effects are about ΔR² 0.0015 (v2) and 0.003 (v1).
- Samples are drawn independently, so on low-volume days two samples share tweets (37% on equinxx).
- Bot-like tweets are kept (20.4% of Top Companies tweets list at least 5 cashtags); the spam-free check covers 2,000 random days only.
- The model may know 2015–2019 market history; it is asked only about authors' views and the regression does the forecasting, but this was not tested.
- About 0.3% of E15 arguments switched to Chinese midway and 0.05% hit the token cap (kept as is).

## 9 Conclusion and Future Work

[GUIDE] 0.75 page together with Section 8. Main takeaways in two or three sentences. Next steps and new questions: a larger independent human-rated sample; removing news and price alerts before measuring; other outcomes (volume, event windows); other model families; whether one measurement can keep the debate's human-like reading and the direct judge's stability.

[GUIDE] Numbers that support each next step: human sample (ICC(2,3) 0.35 on 40 days; detecting a Spearman of 0.43 already needs 40 days at 80% power); news and alerts (each 30-tweet sample holds 1–15 price-alert or ticker-list tweets, median STANCE 0.41, M1 note); other outcomes (next-day volume t 1.30 / −0.26 and 5-day volatility t 1.74 / −0.19 in E15, no signal yet); one measurement with both properties (self-debate keeps the debate's pattern at 27% of its cost but is the least stable, 0.35; the direct question is most stable, 0.79 and 0.89); reading all tweets was dropped by rule (permutation p 0.122, observable ΔR² at most 0.0058 even with about 13 samples).

## Response to Feedback

[GUIDE] 0.25 page, or move to the appendix if space is short. The midterm report's version of this section received full marks; same pattern: one row per comment, what changed, where.

| Feedback | What we changed | Where |
|---|---|---|
| Midterm report: split the intro into motivation, research questions and method | | 1.1–1.3 |
| Midterm report: say how the small human annotation will be interpreted | | 5.3 |
| Midterm report: report results without Tesla | | Table 1, 6.2 |
| Final presentation: what does the debate clean up? | | 6.3 |
| Final presentation: did you try self-critique in one prompt? | | 6.2 |

[GUIDE] Facts for the "What we changed" column: the interpretation rules were written and finalised on 2026-11-09, before any model–human comparison was computed, then run once on 2026-11-10 (Section 5.3); the without-TSLA results were added for E15 (5,028 days), E12 (46 tweets) and H2c (16 days; the differ stratum keeps 3 days, so that comparison is reported as not possible); the self-critique experiment E17 (2,400 calls, 2026-11-23) and the "what the debate changes" analysis answer the two final-presentation questions. Midterm score for reference: 7.25 / 8; the three comments cost 0.25 each (motivation, evaluation plan, clarity).

## AI Usage Statement

[GUIDE] Course policy requires citing AI-generated content with the prompts used. Decide as a team what to disclose (for example, that an AI assistant wrote analysis code and drafted this outline, and that the report text was written by the team).

[GUIDE] Things that may need disclosure: the argument-quality audits of the pilots and first full run, and the M1 error analysis of the 20 differ days, were judged by the AI assistant and not re-checked by a person (Appendix A.3, Section 6.2); the experiment cards and this outline were drafted with an AI assistant. The model under study (Qwen2.5) is the object of the research, not a writing aid.

## References

[GUIDE] Full entries for every paper cited, including the new ones: Ranco et al. 2015, Oliveira et al. 2017, Checkley et al. 2017, Zheng et al. 2023 (MT-Bench), and any self-critique paper you cite.

[GUIDE] Methods and resources the text relies on, to cite if you use them (check the full entries yourselves): Antweiler & Frank 2004 (disagreement index); Parkinson 1980 (high–low volatility estimator); Corsi 2009 (HAR model); Diebold & Mariano 1995 and Newey & West 1987 (forecast comparison, standard errors); Holm 1979 (multiple-testing correction); Shrout & Fleiss 1979 (ICC); Spearman 1910 and Brown 1910 (Spearman–Brown formula); Araci 2019 and the ProsusAI/finbert model (FinBERT); the Qwen2.5 technical report (Qwen team 2024); Ollama; Metin et al. 2020 (Top Companies dataset); the equinxx Kaggle dataset.

## Appendix A: Additional Experiments and Ablations

[GUIDE] Every experiment the main text does not use, one short paragraph each: what was done, the data, the result, and why it mattered for the design. The facts for each are below in timeline order; rewrite them in your own words under the same A.1–A.12 headings.

### A.1 FinBERT Disagreement Baseline

[GUIDE] Card P2 (exploratory, 2026-10-18; results/finbert_disagreement.txt). Data: all 49,923 kept tweets on the 856 text-universe days of equinxx (text with links replaced by `[URL]`); a second version with at most 20 tweets per day (`sample(min(n, 20), random_state=0)`, without replacement) to mimic the planned LLM budget; split as the baseline (train 662, test 194 stock-days, cut 2022-06-14).

[GUIDE] Setup: `ProsusAI/finbert` on MPS (Apple GPU), batch 128, truncated at 96 tokens, softmax over positive, negative, neutral (`code/analysis/finbert_score.py`). Per tweet c = P(pos)/(P(pos) + P(neg)), d = 1 − |2c − 1|. Daily features: D_prob (mean d), D_af (Antweiler–Frank from argmax labels), D_op (mean d over non-neutral tweets only), neu (neutral share), bull (mean c). Missing values filled with the training mean; z-scored with training mean and SD; each feature added to B1 and B2; day-clustered SE; 95% CI of the test MSE change from a 2,000-draw day-block bootstrap of test days.

[GUIDE] Results: 49,923 tweets → positive 10.4%, negative 13.3%, neutral 76.3%. Added to B2 (test R² 0.495): D_prob −0.017 (0.015), R² 0.501, ΔMSE 0.0014 [0.0001, 0.0026]; D_af 0.001 (0.016), 0.495, −0.0000 [−0.0001, 0.0000]; D_op −0.018 (0.014), 0.503, 0.0017 [0.0003, 0.0033]; neu −0.005 (0.016), 0.496, 0.0001 [−0.0003, 0.0005]; bull −0.049 (0.017), 0.491, −0.0008 [−0.0047, 0.0032]; D_op_20 −0.029 (0.015), 0.507, 0.0025 [−0.0001, 0.0058] (lines 17–26). Added to B1 (0.438): D_prob 0.445, D_op 0.446 (ΔMSE 0.0016 [0.0001, 0.0032]), D_op_20 0.449 (lines 5–14). D_prob correlates 0.61 with the neutral share and −0.21 with today's volatility; D_af correlates 0.42 with the tweet count (lines 30–37).

[GUIDE] Meaning: at most B1 0.438 → 0.449 and B2 0.495 → 0.507, but every disagreement coefficient is negative (more disagreement, lower next-day volatility, the opposite of the theory) and none is significant (|t| about 1.1–1.9). Be ready for the detail: D_prob and D_op on B2 have MSE-change intervals just above 0; they do not count because the sign is wrong, D_prob mostly measures the neutral share (0.61), the count-based D_af does nothing, 9 features × 2 baselines were tried without correction, and the gain is R² 0.006–0.008 on 194 test days. Why it mattered: neutral tweets have c ≈ 0.5 and are scored as maximal disagreement, which led to the stance filter (A.2). It does not show that tweet disagreement is useless, only that a generic sentiment model's version is.

### A.2 Why a Stance Filter Is Needed

[GUIDE] Card P3 (method diagnosis, found 2026-10-18, written up 2026-10-19; used in every run from the v2 pilot on). Problem: d = 1 − |2c − 1| is largest at c = 0.5, which happens both when a tweet takes no side ("$AAPL $TSLA $SPY — good luck this week!", should not count) and when it argues both sides ("revenue jumped, but the valuation is already high", high disagreement). Fix: ask the stance question first and compute disagreement only on stance tweets; keep the stance share as its own variable; keep an unfiltered version for comparison. Evidence sources: FinBERT on 49,923 tweets; 30 random v1 pilot tweets (`random_state=1`); v2 pilots of 200 (Mac) and 500 (Windows); the first full run's 24,421 tweets.

[GUIDE] Results. Share of tweets judged to take a side: v2 pilot 200 tweets, 7B 4-bit, 19%; v2 pilot 500, 7B 8-bit, 13%; v2 pilot 500, 14B 4-bit, 23%; first full run 24,421 tweets, 7B 8-bit 13% (3,233), 14B 4-bit 22% (5,386) (pilot summary.txt files line 28; carc/full_7b.log and full_14b.log line 129). In the v1 pilot audit, tweets with no view still got judge c of 0.6–0.8, i.e. medium-high disagreement. Mean d in the v2 pilots (stance tweets debate/single; no-stance tweets debate/single): 7B 4-bit 0.31/0.25 and 0.50/0.59; 7B 8-bit 0.39/0.36 and 0.55/0.55; 14B 4-bit 0.22/0.25 and 0.46/0.55. In the first full run (14B), the unfiltered D_single_all correlates −0.68 with the stance share (results/full_qwen2.5-14b-instruct-q4_K_M_rq2.txt line 54); the stance share itself correlates 0.36 (14B) and 0.28 (7B) with today's volatility (results/volume_and_absorption.txt lines 20, 41); after filtering, the median day has 4 (14B) or 3 (7B) stance tweets.

[GUIDE] Meaning: without the filter, "disagreement" becomes "share of empty tweets", for FinBERT and LLMs alike. The cost is that only 13–23% of tweets remain, 3–4 per day, which led to using every tweet of the day (E11) and then to reading whole days. Not tested here: whether the stance check is right (it may be strict; 2 of 25 audited tweets per model were plain headlines judged as taking a side); E12 tests it against humans (73% agreement).

### A.3 Pilot Runs and Model Size

[GUIDE] Card P4 (exploratory pilots 2026-10-14, 10-18, 10-19; equinxx, 6 tickers). Data: v1, 50 tweets (8 per ticker plus 2 at random, seed 0; TSLA 10, others 8) from the raw mirror after de-duplication and relevance filtering; `v2_sample.csv`, 500 kept tweets from the text universe (83 per ticker plus 2, seed 0; covers 345 stock-days); Mac v2, a stratified 200 of them (33 per ticker plus 2, seed 0); Windows 7B and 14B, all 500.

| Run | Model, quantisation, runtime | Calls per tweet | Total calls | Time |
|---|---|---:|---:|---|
| v1 (USC CARC cluster) | Qwen2.5-7B-Instruct, bf16, vLLM, A40 GPU | 9 | 450 | load 44 s, generate 11 s |
| v2 Mac | mlx-community/Qwen2.5-7B-Instruct-4bit, MLX, MacBook M3 16 GB | 10 | 2,000 | 65.4 min |
| v2 Windows 7B | qwen2.5:7b-instruct-q8_0, Ollama, RTX 4070 Ti | 11 | 5,500 | 12.9 min |
| v2 Windows 14B | qwen2.5:14b-instruct-q4_K_M, Ollama, RTX 4070 Ti | 11 | 5,500 | 18.0 min |

[GUIDE] Setup: per tweet (v2) stance; single 0–100; single 1–7 (c = (k − 1)/6); 3 personas 0–100; bull argument; bear argument; judge 0–100; judge 1–7; on Windows a second judge call with the arguments swapped. v1 also tried a one-word answer ("bullish or bearish", reading the top-20 log-probabilities of the first token) and 3 samples of the 0–100 question at temperature 1.0. Greedy decoding otherwise; numbers capped at 8 tokens, arguments at 160; seed 0; vLLM `max_model_len` 4096 with `gpu_memory_utilization` 0.85 (v1) / 0.88 (v2); Ollama num_ctx 2048, 4 parallel. Compute was matched: 3 samples = 3 personas = 3 debate calls. Smoke test 10 tweets in 0.4 minutes.

[GUIDE] Results. Debate flips the single call's direction: v1 24% (Spearman of debate d vs single d 0.48); Mac 7B 26% (0.50); Windows 7B 24% (0.40); Windows 14B 17% (0.62). v1 debate d SD 0.26, spread over all 5 histogram bins [5, 23, 4, 7, 11], so the biggest risk (every tweet the same score) did not occur; the 3 temperature-1.0 samples were almost identical (mean spread 0.07, 49 of 50 in the lowest bin); token probabilities were overconfident (46 of 50 d in the lowest bin). v2 personas disagree in direction on only 6% (Mac), 14% (7B), 3% (14B) of tweets and correlate 0.87 / 0.80 / 0.93 with the single call. The 1–7 scale bunched (46% of Mac judge answers were 5). 7B vs 14B on the same 500 tweets: judge order-swap Spearman 0.80 vs 0.93; direction flips after the swap 8% vs 10%; mean c 0.673 → 0.645 vs 0.615 → 0.578; most common judge value 0.85 for 40% vs 20%; stance 13% vs 23%; debate flips single 24% vs 17%; mean d on stance tweets debate/single 0.39/0.36 vs 0.22/0.25.

[GUIDE] Argument audits (judged by the AI assistant, "not yet checked by a person" in the files): 7B v1, 30 tweets: misread tweet 4, self-contradiction 4, at least one serious error 8 of 30 (27%), one side refused to argue 7, no stance about 6, judge gave 0.85 eleven times. 14B vs 7B on 25 random tweets of the 2,757 both called stance tweets in the first full run (`random_state=1`): serious errors 14B 4 (16%), 7B 5 (20%); bear side refused about 17 (14B) and 12 (7B) times.

[GUIDE] Meaning: debate scores vary and differ from the single call, while repeated sampling and personas barely do; the 14B debate is closer to its own single call (17% flips) and more decisive on stance tweets, so part of 7B's "difference" is small-model instability. 14B is more stable, bunches less and finds more stance tweets, so every main run uses 14B. Dropped designs: the 1–7 scale, token probabilities, repeated sampling as an arm. Source conflicts to know: the v1 three-sample temperature is 0.8 in carc/README.md but 1.0 in `pilot_debate.py` line 120 (the existing results match 1.0); `results/2026-10-14-pilot-v1-wordbug/` is a first version with a tokenisation bug, kept only for comparison; the CARC bf16 500-tweet job was queued and its result was not found.

### A.4 Validity Checks

[GUIDE] Card P5 (exploratory, 2026-10-19). Part A, judge order swap: the Mac v2 200 tweets, arguments reused unchanged, the judge asked again with the bear argument first (`carc/validity_a_swap.py`), 7B 4-bit MLX, 200 calls, greedy, 8 tokens. Results on all 200 / the 38 stance tweets: Spearman of c 0.81 / 0.88; of d 0.71 / 0.88; identical c 39% / 58%; mean |Δc| 0.117 / 0.066; direction flips 5% / 3%; mean c bull first → bear first 0.676 → 0.605 / 0.767 → 0.712; for reference debate d vs single d 0.50 / 0.47 (carc/results/2026-10-19-validity-a-swap/summary.txt lines 3–19). Repeated on the 500 Windows tweets: 7B 8-bit 0.80, 14B 4-bit 0.93. Meaning: the score is mostly driven by the tweet, but the judge favours the side read first by about 0.07, so every later run asks both orders and averages.

[GUIDE] Part B, extreme groups: equinxx training period only (selected days between 2021-10-07 and 2022-06-13). B2 fitted on training days; residual = actual − predicted; per ticker the 5 most positive and 5 most negative residual days, 30 vs 30 days (mean residuals +0.76 / −0.67; mean log volatility −3.75 / −3.70; median tweets 16 / 18). 8 kept tweets per day (seed 0, without replacement) = 480 planned, scored round-robin; 406 finished (6–8 per day). 6 calls per tweet (stance, single, bull, bear, judge, swapped judge) with the 7B 4-bit MLX model = 2,436 calls; the first round of 233 tweets took 55 minutes; total time not recorded. Two-sided Mann–Whitney U, rank-biserial r (positive = higher on surprisingly volatile days); with 30 vs 30, about |r| ≥ 0.3 is needed for p < .05.

| Measure | Surprisingly high | Surprisingly low | r | p | Days |
|---|---:|---:|---:|---:|---:|
| Debate, all tweets, both orders | 0.560 | 0.579 | −0.05 | 0.762 | 60 |
| Single, all tweets | 0.497 | 0.518 | −0.03 | 0.848 | 60 |
| FinBERT D_prob | 0.401 | 0.426 | −0.19 | 0.201 | 60 |
| Debate, stance tweets, both orders | 0.410 | 0.297 | 0.28 | 0.159 | 35 |
| Single, stance tweets | 0.227 | 0.256 | −0.11 | 0.594 | 35 |
| Stance share | 0.155 | 0.142 | 0.02 | 0.908 | 60 |

[GUIDE] Part B meaning (carc/results/2026-10-19-validity-b-extremes/summary.txt lines 4–12): with all tweets no measure separates the two groups; on stance tweets the debate points the hypothesised way but not significantly, and it shrank as data were added (first round of 233 tweets on 25 days: 0.434 vs 0.250, r 0.37, p 0.13; final r 0.28). So no clear link; the stance filter is needed and the main experiment must read more tweets per day. Part C (a planned 60-tweet mini human labelling) was never completed because the team could not meet; only the template exists, and E12 replaced it.

### A.5 First Full Run (Tweet Ambiguity, Discarded)

[GUIDE] Card V1 (planned RQ2 main test without its own pre-registration; run the night of 2026-10-19 to early 10-20; voided 10-20). Data: 856 text-universe days, at most 50 kept tweets per day (`sample(min(n, 50), random_state=0)`) = 24,421 tweets; same 70/30 split. Setup: `carc/full_run.py`, both 14B Q4_K_M and 7B Q8_0, Ollama on the RTX 4070 Ti, 4 workers, num_ctx 2048 (longest prompt 540 tokens for 14B, 514 for 7B), temperature 0, seed 0, round-robin order. Phase 1 (every tweet): stance + single call. Phase 2 (stance tweets only, 7 calls): 3 personas, bull, bear, judge in both orders. 14B: 5,386 stance tweets (22%), 86,544 calls, phase 1 67.7 min, phase 2 170.1 min, about 4 h. 7B: 3,233 (13%), 71,473 calls, 42.1 and 74.9 min, about 2 h.

[GUIDE] Procedure: daily D_debate (main; mean d over stance tweets, judge c averaged over two orders), D_debate_one (one order), D_single, D_persona, P_spread (SD across personas), D_single_all (unfiltered), AF_debate and AF_single, view_share, and FinBERT's D_op; days without a stance tweet filled with the training mean; training z-scores; each added to B2 and B1; 2,000-draw test-day bootstrap; Spearman with the B2 residual on training days. Robustness (`full_run_robustness.py`, refits B2 per subset, 1,000 draws) and next-day log volume (`volume_and_absorption.py`).

[GUIDE] Results on B2 (test R² 0.495), 14B / 7B, t / test R² / ΔMSE [95% CI]: D_debate 1.6 / 0.488 / −0.0016 [−0.0035, 0.0002] and 1.2 / 0.494 / −0.0003 [−0.0015, 0.0009]; D_single 0.8 / 0.491 / −0.0010 [−0.0022, 0.0001] and 2.3 / 0.485 / −0.0023 [−0.0048, 0.0000]; D_persona 0.9 / 0.490 / −0.0011 [−0.0024, 0.0002] and 2.9 / 0.495 / −0.0000 [−0.0020, 0.0019]; AF_debate 0.5 / 0.495 / 0.0000 [−0.0005, 0.0006] and −0.4 / 0.494 / −0.0003 [−0.0010, 0.0004]; view_share −1.5 / 0.493 / −0.0004 [−0.0020, 0.0011] and −1.1 / 0.495 / 0.0000 [−0.0009, 0.0010] (results/full_*_rq2.txt lines 7–15). Days with a stance tweet 792 / 731. Training-day Spearman with the volatility surprise: 14B D_debate 0.061 (p 0.129); 7B D_single 0.082 (p 0.050), D_persona 0.083 (p 0.048). Robustness: on ≥ 5 and ≥ 8 stance-tweet days and without TSLA, D_debate's ΔR² ranges from −0.008 to +0.018 with no consistent gain (B2 itself becomes unstable: test R² 0.254 and 0.098 for 14B, with 95 and 77 test days). Volume target: baseline test R² 0.577; 14B D_debate t 1.7, ΔR² +0.004, ΔMSE interval [−0.0005, 0.0016]. Correlation with today's market: 14B D_debate −0.04 with today's volatility, 0.12 with today's volume; only view_share reaches 0.36. The 7B AF_single made B2 significantly worse (ΔMSE −0.0008 [−0.0016, −0.0001]); the only interval above 0 is FinBERT's D_op (wrong sign).

[GUIDE] Meaning: no model and no arm beat B2 on the test set, and the debate was no better than the single call. Why it was voided: d measures how ambiguous each tweet is, not investor disagreement (2 strong bulls + 2 strong bears give 0.1; 4 ambiguous tweets give about 1); it did not even track today's volatility (−0.04); with 3–4 stance tweets per day AF can take only a few values (with 4 tweets: 0, about 0.87, 1). What was kept: all per-tweet scores (reused in E11), the baseline, FinBERT, pilots and reliability results. The test set had been seen once; report that. Lesson for the report: the pilots checked spread and stability, not whether the score matched the concept.

### A.6 Power Analysis Before the Day-Level Test

[GUIDE] Card E13P (part of the E13 pre-spec, 2026-10-20; results/e13_power.txt; no E13 measurement used, no model calls). Data: the real equinxx panels with 856 days (≥ 10 tweets) and 1,249 days (≥ 5), target next-day log Parkinson volatility, E13's real controls (on 856 days also the stance variables, the no-stance flag, two earnings dummies and E11's B as a sentiment stand-in; on 1,249 days without the tweet-level and sentiment stand-ins). Stand-in measures: Gaussian noise, E11's debate SD of c, E11's debate AF.

[GUIDE] Procedure: regress the real y on the controls to get ŷ and residuals e; simulate y_sim = ŷ + e·w_day + β·z, where w_day is a ±1 Rademacher sign per trading day (wild cluster bootstrap by day, keeping heteroscedasticity and same-day correlation while breaking any real e–z link), z is the stand-in residualised on the controls, and β is set so z adds a chosen ΔR² (grid 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02). 2,000 simulations per cell, `default_rng(0)`; power = share of day-clustered |t| beyond the cut-off at α 0.05 and 0.01 (= 0.05/5, the strictest Holm step); size = rejection rate at β = 0. Analytic check: minimum detectable ΔR² = (z₀.₉₇₅ + z₀.₈)²/n × (1 − R²). H2a: two measures with correlation ρ (0.5, 0.7, 0.9), y depends on the first only. H2c: ρ_min = tanh((z₀.₉₇₅ + z₀.₈)/√(n − 3)).

[GUIDE] Results: controls-only R² 0.5751 (856 days) and 0.5948 (1,249). Power at α 0.05 for ΔR² 0.002 / 0.003 / 0.005 / 0.0075: Gaussian n 856 0.56 / 0.74 / 0.92 / 0.98 (size 0.058); SD stand-in 0.64 / 0.81 / 0.96 / 0.99 (size 0.054); AF stand-in 0.60 / 0.78 / 0.95 / 0.99 (size 0.060); Gaussian n 1,249 0.65 / 0.82 / 0.96 / 1.00 (size 0.057). Analytic 80%-power ΔR²: 0.0039 (856) and 0.0025 (1,249) at α 0.05. H2a at n 1,249 and ΔR² 0.003 / 0.005 / 0.01 / 0.02: ρ 0.5 0.81 / 0.96 / 1.00 / 1.00; ρ 0.7 0.60 / 0.81 / 0.98 / 1.00; ρ 0.9 0.26 / 0.39 / 0.67 / 0.91; n 856, ρ 0.9 0.21 / 0.29 / 0.50 / 0.78. H2c: minimum detectable Spearman 0.49 (30 days), 0.43 (40), 0.35 (60).

[GUIDE] Meaning: it fixed three design choices: the 1,249-day sample (power 0.82 vs 0.74 at ΔR² 0.003), 40 human-rated days × 3 raters, K = 30. Sizes of 0.054–0.060 show the day-clustered test does not over-reject. H2a is the weakest link: E13's debate and direct SPLIT correlate 0.68 (about the ρ 0.7 row, power about 0.81 at ΔR² 0.005), so whether the debate is better needs human ratings, not only regression. Correction written after E14: the simulation assumed noise-free measures; with a single-sample retest of 0.58 the observable ΔR² is about six tenths of the true one, so 80% power corresponds to a true ΔR² of about 0.005, not 0.003, and calling E13's null "well powered" was too strong.

### A.7 7B vs 14B on SPLIT

[GUIDE] Part of E14 (2026-10-21; results/e14_qwen2.5-14b-instruct-q4_K_M.txt lines 26–27; E14 pre-spec §7). Data: the same 200 v1 records (seed 0 and seed 1 samples of the 100 E14 days). Setup: `qwen2.5:7b-instruct-q8_0` ran the full v1 10-call recipe on them (2,000 calls, 13.4 minutes, parse failures 0), compared with the 14B readings. Results: 7B vs 14B Spearman, debate SPLIT −0.25, direct SPLIT 0.08, debate LEAN 0.78; 7B's own seed 0 vs 1 retest of debate SPLIT 0.35 (14B 0.58). Follow-up checks (pre-spec §7): when the bear side concedes, 14B's SPLIT is 0.17 vs 0.52 otherwise, 7B's 0.53 vs 0.57 (almost no reaction); SPLIT vs |LEAN| 14B −0.83, 7B +0.54 (wrong direction); 7B's direct SPLIT has SD 0.04 (nearly constant); correlation with FinBERT's bearish-tweet share 14B 0.44, 7B −0.13. Meaning: LEAN does not depend on model size, SPLIT does: the 7B model cannot make this judgment, the 14B model passes several independent checks; only one capable model was validated (Section 8).

### A.8 Ablation of the Debate

[GUIDE] Card E16 (2026-10-23, run 12:12–12:25; comparisons and expectations written in advance in `topic/2026-10-23-e16-prespec.md` §3, descriptive only; results/e16_qwen2.5-14b-instruct-q4_K_M.txt; no prices). Data: 200 Top Companies days with > 30 tweets, two samples each (seed 0 = v1 sample, seed 2 = first v2 sample, both bull first and oldest first) = 400 records, reusing E15's bull and bear arguments so the only change is what the judge sees. Days: the 20 H2c differ days, the 20 H2c random days, and 160 more random days (`random_state=1`); in all TSLA 51, MSFT 49, GOOGL 39, AMZN 35, AAPL 26 (the 160: MSFT 46, GOOGL 37, AMZN 29, TSLA 27, AAPL 21). Input `e16_days.jsonl`, SHA-256 `ec347fab…e644c1`.

[GUIDE] Setup: five judge inputs: both (tweets + both cases, from E15), bear only (tweets + bear case, "Check this case against the tweets themselves."), bull only, cases only without tweets ("Two analysts read the same day of tweets about {ticker}. Each wrote the strongest case for one side."), and direct (tweets only, from E15). 6 new calls per record ({SPLIT, LEAN} × 3 new inputs), 2,400 calls, 13.4 minutes, 16-token numbers, hash `aa92d6abe017c168`; only SPLIT analysed. Comparisons: ① seed 0 vs 2 retest with difference from "both" (paired day bootstrap, 2,000 draws, `default_rng(0)`); ② agreement with "both" on the same sample; ③ SPLIT when the bear concedes vs not; ④ whether the judge reads only the cases. Expectations written in advance: bear only ≈ both; bull only clearly worse; bear only reacts to concession as much as both.

| Judge input | ① Retest [95% CI] | Minus both [95% CI] | ② Agreement with both | ③ SPLIT bear concedes / not | Gap |
|---|---|---|---:|---|---:|
| Both | 0.52 [0.41, 0.63] | – | – | 0.147 / 0.396 | 0.249 |
| Bear only | 0.55 [0.44, 0.66] | +0.03 [−0.06, +0.12] | 0.84 | 0.158 / 0.256 | 0.098 |
| Bull only | 0.53 [0.41, 0.63] | +0.01 [−0.09, +0.11] | 0.82 | 0.193 / 0.326 | 0.134 |
| Cases only | 0.58 [0.48, 0.67] | +0.06 [−0.05, +0.18] | 0.70 | 0.165 / 0.560 | 0.395 |
| Direct | 0.79 [0.72, 0.84] | +0.27 [+0.16, +0.38] | 0.62 | 0.305 / 0.537 | 0.232 |

[GUIDE] Results and meaning: the bear concedes on 45.0% of samples; parse failures 0. Against the expectations: bear only ≈ both held; bull only was not worse (0.53, 0.82), so "forcing the bear to look for counter-evidence is the key" is not supported; bear only reacts much less to concession (0.098 vs 0.249). One side's case works as well as both, so the two-sided structure brings no measurable stability. The cases mainly carry "this side has no evidence": the judge without tweets relies on it most (gap 0.395), with tweets it partly corrects. Every debate variant is less stable than direct (0.52–0.58 vs 0.79). With the human ratings (rq1.txt line 40, random 20 days, descriptive): both 0.43, direct 0.40, bear only 0.36, bull only 0.42, cases only 0.71.

### A.9 Split-Half Stability of Tweet-Level Measures

[GUIDE] Card X1 (exploratory, 2026-11-17; results/explore_1117.txt; no new calls). Data: E11's 856 days and 49,923 tweets (11,723 stance tweets); the 40 H2c days; the E13 panel (1,249 days) and E11's 856. Procedure: 50 random split-halves (each tweet to half A or B with probability 0.5, `default_rng(0)`), daily AF and B per half, Spearman across days, averaged over 50 splits, then Spearman–Brown ρ_full = 2ρ_half/(1 + ρ_half); a day enters only if both halves have at least one counted tweet (correlation needs > 10 days). FinBERT uses all tweets (no stance filter), so it has more days.

[GUIDE] Results: AF half → full length: debate 0.27 → 0.42 (590 days), single 0.29 → 0.45 (594), personas 0.28 → 0.44 (595), FinBERT 0.23 → 0.37 (679); B: 0.23 → 0.37, 0.27 → 0.43, 0.27 → 0.42, 0.33 → 0.49 (lines 5–12). 94.2% of debate stance tweets are bullish (line 13). Closeness to single raters on the H2c days (mean of per-rater Spearman, all 40 / random 20): human vs human 0.17 / 0.08; tweets + both cases 0.42 / 0.32; + bull case 0.24 / 0.20; + bear case 0.26 / 0.21; tweets only −0.13 / 0.25; cases only 0.06 / 0.42 (lines 17–30). Regression tables in Antweiler & Frank's layout: E13 debate SPLIT +0.021 (t 1.97) without sentiment, +0.012 (1.08) with LEAN (LEAN −0.031, t −2.25), direct SPLIT +0.006 (0.39), R² 0.5945 → 0.5978 (lines 35–47); E11 AF alone single +0.023 (2.05), personas +0.026 (2.18), debate +0.019 (1.55), FinBERT −0.003 (−0.19); with B +0.015 (1.16), +0.016 (1.22), +0.002 (0.17), −0.001 (−0.05) (lines 61–70). This E11 table adds the earnings dummies, which is why the debate t is 1.55 rather than the official 2.10 (A.10 reproduces 2.10).

[GUIDE] Meaning: all four tweet-level methods reach 0.37–0.45; the debate is not more stable, partly because nearly every stance tweet is bullish and AF is near 0 on most days. The debate is closest to single raters, but humans agree with each other at only 0.17, so this is descriptive. Every SPLIT or AF effect disappears once LEAN or B is controlled.

### A.10 Tables in the Style of Antweiler & Frank

[GUIDE] Card X2 (exploratory, 2026-11-18, requested by a teammate; results/explore_1118.txt; no new calls). Part A, E12 per-arm accuracy against the ≥ 3/5 majority (unweighted; 91 tweets have a majority): single call 3-class accuracy 0.64, macro-F1 0.46, direction accuracy on stance tweets 0.69; debate 0.54, 0.47, 0.56; annotators vs the other four 0.66–0.78, macro-F1 0.61–0.70. Lower than the weighted 95% and 94% because 40 of 100 tweets were chosen where the methods disagree. Persona scores link to only 22 of the 80 annotated stance tweets, so personas were not evaluated (lines 3–9).

[GUIDE] Part B, H2c distance per judge input (all 40 days; MAE to raters A / B / C, MAE to the mean, ρ to the mean, mean SPLIT, shift vs tweets only): tweets only 0.344 / 0.342 / 0.438, 0.309, −0.20, 0.636, 0; + bull case 0.219 / 0.263 / 0.303, 0.180, 0.35, 0.349, −0.287; + bear case 0.216 / 0.243 / 0.300, 0.176, 0.39, 0.270, −0.366; both (debate) 0.213 / 0.235 / 0.327, 0.203, 0.55, 0.317, −0.320; cases only 0.379 / 0.295 / 0.422, 0.326, 0.11, 0.585, −0.051; human vs human 0.266, 0.284, 0.372, mean human rating 0.367 (lines 15–20). MAE to the mean on the 20 differ days: 0.463, 0.183, 0.121, 0.195, 0.446; on the 20 random days: 0.156, 0.178, 0.232, 0.212, 0.207. Examples: AAPL 2019-01-03 debate 0.05, direct 0.85, raters 0.10; TSLA 2018-03-29 debate 0.30, direct 0.85, raters 0.83.

[GUIDE] Part C, regression tables in the layout of Antweiler & Frank's Table 9 (coefficient (t), day-clustered, ticker FE): check against the official E11 test, debate AF t 2.10, n 856. E13 (controls: log σ and its 5/22-day means, log VIX, earnings today and tomorrow; volume rows add today's log volume and its means): debate SPLIT on next-day volatility +0.012 (1.08), volume +0.008 (0.94), 5-day volatility +0.008 (1.14); direct +0.006 (0.39), +0.020 (1.82), +0.021 (2.44). E11 with B (E11's own controls): next-day volatility AF debate +0.010 (0.70), single +0.022 (1.70), personas +0.023 (1.72), FinBERT −0.001 (−0.06); without B +0.026 (2.10), +0.030 (2.53), +0.032 (2.62), −0.003 (−0.20) (lines 42–70). Meaning: disagreement predicts volatility, volume and 5-day volatility only until sentiment is controlled; the single 5-day t of 2.44 is exploratory and uncorrected. Any argument lowers SPLIT by about 0.3, toward the raters; the inputs closest to the raters are the least stable (0.52–0.58 vs 0.79).

### A.11 Overlap Between Samples

[GUIDE] Card X4 (exploratory, 2026-11-18; results/explore_1118c.txt). Data: the 100 E14 equinxx days (77 TSLA; tweets per day median 93, min 32, max 434), 6 samples each; Top Companies' 6,282 days, seed 0 vs 2. Overlap = Σ min(c_A(w), c_B(w)) / Σ c_A(w) over tweet texts (multiset). Sets as in E14 (m = 1, 2, 3, one order per sample); split at the 1 vs 1 median overlap (30%) and a strict group ≤ 20%; 2,000-draw day bootstrap, `default_rng(0)`. Expected overlap of two independent 30-tweet samples from n tweets is about 30/n (about 32% at n 93, 7.5% at n 400; a derivation, not a file number).

[GUIDE] Results: equinxx overlap m = 1 mean 37% (median 30%, > 50% on 21 days); m = 2 49% (45%, 41 days); m = 3 55% (53%, 58 days). Retest debate / direct: all 100 days m = 1 0.63 [0.48, 0.75] / 0.54 [0.35, 0.68], m = 3 0.83 [0.76, 0.88] / 0.66 [0.49, 0.79]; low overlap (54 days, 136 tweets per day) m = 1 0.57 / 0.43, m = 3 0.84 [0.74, 0.90] / 0.55 [0.28, 0.76]; high overlap (46 days, 70 tweets) m = 1 0.70 / 0.68, m = 3 0.81 / 0.77; overlap ≤ 20% (25 days, 205 tweets) m = 1 0.58 / 0.64, m = 3 0.81 / 0.50. Per day, Spearman(overlap, |A − B|) debate −0.10, direct −0.17. Top Companies: mean 8% (median 7%), > 50% on 4 days. Meaning: overlap inflates the direct arm, not the debate, so the debate's lead on equinxx survives and grows (0.84 vs 0.55 on low-overlap days); Top Companies numbers are close to independent samples. Caveats: low-overlap days are also busier days, and the 54- and 25-day groups have wide intervals (in the ≤ 20% group the direct arm even falls from m = 1 to m = 3).

### A.12 Position Bias

[GUIDE] Card X5 (exploratory, 2026-11-18; results/explore_1118d.txt; MT-Bench-style swap test, Zheng et al. 2023; no new calls). Data: every record already had both orders: E11's 11,723 stance tweets (judge bull first vs bear first), E13's 1,249 days (debate bull/bear first; direct oldest/newest first), E15's 6,285 days (seed 0, same sample). Measures: Spearman between orders across days, mean of each order, mean B − A, mean |A − B|; for E11 the share with the same side (ties at 0.5 dropped).

[GUIDE] Results: E11 same side 96.4%, mean P(bullish) 0.865 bull first vs 0.843 bear first, mean |difference| 0.038. Day level (n, Spearman, mean A, mean B, B − A, mean |A − B|): E13 debate SPLIT 1,249, 0.88, 0.199, 0.229, +0.030, 0.050; E13 direct SPLIT 0.83, 0.381, 0.396, +0.014, 0.068; E13 debate LEAN 0.97, 0.646, 0.632, −0.014, 0.026; E13 direct LEAN 0.92, 0.614, 0.614, −0.001, 0.047; E15 debate SPLIT 6,285, 0.88, 0.300, 0.326, +0.026, 0.057; E15 direct SPLIT 0.87, 0.407, 0.413, +0.006, 0.049; E15 debate LEAN 0.94, 0.592, 0.565, −0.027, 0.036; E15 direct LEAN 0.88, 0.558, 0.556, −0.002, 0.044. For comparison, two different samples give debate SPLIT 0.53 (cost_reliability.txt line 8). Meaning: order matters little (SPLIT 0.83–0.88, LEAN 0.88–0.97); bear first makes a day look slightly more divided (+0.03) and tweet-level bear first slightly less bullish (−0.022), both cancelled by averaging the orders; the instability comes from which tweets are sampled. Not tested: length bias or self-preference.

## Appendix B: Prompts

[GUIDE] The frozen prompts: bull and bear analysts, judge, SPLIT, LEAN, STANCE, self-debate, self-critique.

[GUIDE] Texts below are copied from the code (`code/carc/pilot_v2.py`, `full_run.py`, `e13_day_run.py`, `e14_run.py`, `e16_run.py`, `e17_run.py`); {braces} are filled in per call. Put them in the appendix as code-formatted blocks.

### B.1 Tweet-Level Prompts (pilots, first full run, E11, X3)

```
System: You are a careful financial analyst. You read one tweet about one stock at a time.

Persona system prompts (replace the system prompt):
  You are a retail day trader who watches price momentum and social media buzz.
  You are a long-term fundamental investor who cares about earnings, products and competition.
  You are a cautious risk analyst at a bank who looks for what could go wrong.

Ask template: Stock: {ticker}
Tweet: {text}

{question}

Stance (VIEW): Is the author saying, or clearly implying, that {ticker}'s stock will go up or go down? Answer with exactly one lowercase word: yes or no.

Single call / persona (NUMBER): How likely is it that the author is bullish on {ticker} (expects it to go up) rather than bearish? Reply with only an integer from 0 to 100, where 100 = clearly bullish, 0 = clearly bearish, and 50 = no clear lean.

Argument (side = bullish or bearish): Stock: {ticker}
Tweet: {text}

Make the strongest possible case, in at most three sentences, that this tweet shows the author is {side} on {ticker}. Argue only that side, and use only what the tweet says.

Judge (bull first): Stock: {ticker}
Tweet: {text}

Argument that the author is BULLISH:
{bull}

Argument that the author is BEARISH:
{bear}

Weigh both arguments against the tweet itself. {question}

Judge (bear first): the same with the BEARISH argument first and the BULLISH argument second.

Pilot only (dropped): Rate the author's stance on {ticker} on a 1–7 scale: 1 = clearly bearish, 2 = bearish, 3 = slightly bearish, 4 = no clear lean, 5 = slightly bullish, 6 = bullish, 7 = clearly bullish. Reply with only the number.
```

### B.2 Day-Level Prompts (v1, hash 68e6378239b605f1; E13, E15, E16, X3, E17)

```
System: You are a careful financial analyst. You read one day of tweets about one stock.

Tweet block: Stock: {ticker}
Tweets about {ticker} posted after the previous market close and up to the close on {date} ({k} shown of {n}, in posting order):
[1] ...
[k] ...
(The newest-first version says "newest first" instead of "in posting order".)

Case (SIDE = BULLISH / BEARISH, dir = up / down): {tweets}

You are the {SIDE} analyst. In at most 120 words, make the strongest case that the authors of these tweets expect {ticker} to go {dir}. Cite tweets by number and use only what they say. If few or none of the tweets support this side, say so plainly instead of inventing reasons.

Judge: {tweets}

{first}

{second}

Check both cases against the tweets themselves. {question}
(first/second = "Case that the authors are BULLISH:\n{bull}" and "Case that the authors are BEARISH:\n{bear}", in either order.)

Direct: {tweets}

{question}

SPLIT: Judge the authors, not the stock: how divided are they about where {ticker} is heading? Answer with one integer from 0 to 100: 0 = they all lean the same way, or none of them takes a side; 100 = they are evenly split, with real support on both sides. Reply with only {"score": <integer>}.

LEAN: On balance, do the authors lean bullish or bearish on {ticker}? Answer with one integer from 0 to 100: 0 = clearly bearish, 50 = balanced or no lean, 100 = clearly bullish. Reply with only {"score": <integer>}.

JSON schema for numeric answers: {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
```

### B.3 STANCE (v2, hash 172f1d919fb472bb) and the E16 Ablation Prompts (hash aa92d6abe017c168)

```
STANCE (asked with the direct prompt, tweets oldest first): What share of these tweets state or clearly imply a view on whether {ticker} will go up or go down? Answer with one integer from 0 to 100 (the percentage of the tweets shown). Reply with only {"score": <integer>}.

One case only (bear only / bull only): {tweets}

{case}

Check this case against the tweets themselves. {question}

Cases only, no tweets: Stock: {ticker}
Two analysts read the same day of tweets about {ticker}. Each wrote the strongest case for one side.

{first}

{second}

{question}
```

### B.4 Single-Call Self-Debate and Self-Critique (E17, hash b30aefd76bc230f6)

```
Self-debate: {tweets}

Do three things before you answer. First, in at most 60 words, state the strongest evidence in these tweets that the authors expect {ticker} to go up. Cite tweets by number and use only what they say; if few or none of the tweets support this side, say so plainly. Second, do the same for {ticker} going down. Third, in at most 40 words, check both against the tweets themselves. Then answer two questions, each with one integer from 0 to 100.
split: {q_split}
lean: {q_lean}
Reply in JSON with the keys bull, bear, check, split, lean.

Self-critique: {tweets}

You were asked two questions about these tweets, each answered with one integer from 0 to 100.
split: {q_split}
lean: {q_lean}
Your first answers were split = {s} and lean = {l}. In at most 80 words, critique these answers against the tweets themselves: are there tweets that support the other side, or tweets that take no side at all? Then give your final answers, each one integer from 0 to 100. Reply in JSON with the keys critique, split, lean.

({q_split} and {q_lean} = the SPLIT and LEAN questions above without "Reply with only ...". JSON schemas require all keys, strings for the text fields and integers for split and lean. Caps: 450 tokens self-debate, 260 self-critique.)
```

[GUIDE] Hashes, for a sentence in the appendix: each hash is the first 16 hex digits of SHA-256 over the prompt texts and settings (v1: system prompt, header, orders, case, judge, case labels, direct, SPLIT, LEAN, K, num_ctx, token caps, schema; v2: v1 hash + STANCE + seed-to-order table; E16: v1 hash + the two ablation templates + variant list; E17: v1 and v2 hashes + both templates + schemas + caps + seeds; X3 tweet runs: `820424400d4ab5bd`). Analysis scripts refuse records with a different hash.

## Appendix C: Robustness and Human Annotation

[GUIDE] Robustness rows of the main test (level instead of abnormal, day fixed effects, without earnings days, per ticker), secondary outcomes, annotation instructions, rater agreement, leave-one-rater-out.

### C.1 Robustness of the Replication (E15)

[GUIDE] t-values; H1 = debate SPLIT_abn alone; H2a = debate coefficient with direct SPLIT also in the model. Source: results/e15_qwen2.5-14b-instruct-q4_K_M.txt lines 32–42 (all 5 tickers) and results/e15_qwen2.5-14b-instruct-q4_K_M_noTSLA.txt lines 32–42 (without TSLA).

| Variant (all 5 tickers, 6,285 days) | H1 v1 | H1 v2 | H2a v1 | H2a v2 |
|---|---:|---:|---:|---:|
| Main specification | 1.86 | 0.35 | 1.55 | 0.52 |
| Level instead of abnormal | 2.55 | 0.12 | 1.92 | 0.49 |
| Day fixed effects instead of VIX | 1.37 | −0.55 | 0.89 | −0.51 |
| Without earnings-reaction rows | 1.90 | 0.45 | 1.47 | 0.33 |
| Without TSLA | 1.19 | 0.31 | 0.99 | 0.55 |
| 2015–2017 | 0.55 | −0.55 | 0.26 | −0.27 |
| 2018–2019 | 1.87 | 1.00 | 1.75 | 1.18 |
| Without LEAN and abs(LEAN) | 4.18 | 2.69 | | |

[GUIDE] Per ticker (H1 t, v1 / v2): AAPL −0.41 / −1.92, AMZN 2.52 / 1.06, GOOGL 1.59 / 1.66, MSFT −0.47 / −0.02, TSLA 1.56 / 0.59. Spam-free subset (2,000 random days, same-day level values): original t 1.36 (coef +0.0182) vs spam-free t 1.31 (coef +0.0170); the two SPLITs correlate 0.53.

| Variant (without TSLA, 5,028 days) | H1 v1 | H1 v2 | H2a v1 | H2a v2 |
|---|---:|---:|---:|---:|
| Main specification | 1.19 | 0.31 | 0.99 | 0.55 |
| Level instead of abnormal | 1.79 | −0.28 | 1.40 | 0.23 |
| Day fixed effects instead of VIX | 0.43 | −0.04 | −0.36 | −0.01 |
| Without earnings-reaction rows | 1.13 | 0.48 | 0.73 | 0.41 |
| 2015–2017 | −0.53 | −0.84 | −0.61 | −0.32 |
| 2018–2019 | 2.29 | 1.23 | 2.14 | 1.19 |
| Without LEAN and abs(LEAN) | 3.59 | 3.02 | | |

[GUIDE] Without TSLA, more: per ticker as above for the four remaining stocks; spam-free subset 1,623 random days: original t 1.38 (coef +0.0188) vs spam-free t 2.06 (coef +0.0279), the two SPLITs correlate 0.47 (descriptive, uncorrected). Share of SPLIT_abn left after the controls: v1 debate 0.629, direct 0.655; v2 debate 0.595, direct 0.500. Measurement: v1 vs v2 debate 0.75, direct 0.81; debate vs direct 0.71 (v1), 0.76 (v2); SPLIT vs |LEAN| −0.42 (v1), −0.52 (v2); SPLIT vs STANCE 0.41; LEAN mean +0.25, 19.5% of days bearish; bull concedes 14.4%, bear 58.3%; debate SPLIT 0.183 when the bear concedes vs 0.372.

### C.2 Secondary Outcomes

[GUIDE] Next-day log volume (volume HAR controls) and mean log volatility over the next 5 days; not in any correction family.
- E15 (results/e15_…txt lines 45–48): volume v1 +0.0061, t 1.30, p 0.195 (controls R² 0.8386); v2 −0.0013, t −0.26, p 0.794; 5-day volatility v1 +0.0071, t 1.74, p 0.083 (controls R² 0.6622); v2 −0.0008, t −0.19, p 0.849.
- E15 without TSLA (noTSLA file lines 45–48): volume v1 t 0.49 (p 0.623), v2 −0.14 (0.891); 5-day v1 t 1.83 (p 0.067), v2 −0.01 (0.991).
- E13 (results/e13_…txt lines 36–39): volume debate +0.0075, t 0.94, p 0.346; direct +0.0195, t 1.82, p 0.068; 5-day debate +0.0080, t 1.14, p 0.253; direct +0.0208, CI [+0.0041, +0.0375], t 2.44, p 0.015 (uncorrected, one of four).
- E11 (results/e11_…txt lines 49–63): volume (controls R² 0.7369) debate t 1.34, single 1.53, personas 1.47, FinBERT −0.12, Holm p 0.503 / 0.503 / 0.503 / 0.908; 5-day (controls R² 0.7449) 0.50, 0.82, 0.87, 1.26, Holm p 1.000 / 1.000 / 1.000 / 0.836.

### C.3 Robustness of the Equinxx Tests (E13, E11)

[GUIDE] E13 (results/e13_…txt lines 25–33), H1 t / H2a t: level instead of abnormal 0.43 / 0.57; ≥ 10 tweets (856 days, as E11) 1.08 / 1.07; day fixed effects instead of VIX 0.14 / 0.51; without earnings-reaction rows 0.79 / 0.87; without TSLA 0.60 / 0.18; without the LEAN control 1.97; per ticker H1 t AAPL 0.27, AMD 1.41, AMZN 0.20, META −0.47, NIO 0.98, TSLA 1.29.

[GUIDE] E11 (results/e11_…txt lines 27–36), t for debate / single / personas / FinBERT: AF primary 2.10 / 2.53 / 2.62 / −0.20; shrunk AF (Beta(1,1)) 2.04 / 2.49 / 2.49 / −1.63; pooled over 3 days 2.67 / 2.84 / 2.75 / 0.26; days with ≥ 5 stance tweets 0.81 / 1.76 / 1.76 / −0.37; without TSLA 1.90 / 1.99 / 2.21 / 0.14; controlling for B 0.70 / 1.70 / 1.72 / −0.06; SD of c 2.66 / 2.27 / 2.70 / –. Per ticker AF_debate t: AAPL 0.80, AMD −0.12, AMZN 1.11, META 2.20, NIO −0.34, TSLA 0.60.

### C.4 Annotation Protocols

[GUIDE] E12 (tweets): 100 tweets in one spreadsheet (`E12_TEMPLATE.xlsx`, built by `code/carc/e12_make_sheet.py`, 2026-10-21); each row shows only the ticker and the tweet, in shuffled order (seed 1); options bullish, bearish, no view; 5 annotators, each alone, no discussion, no AI tools, about 10–15 seconds per tweet; the key file mapping items to strata and model scores was not shared. The analysis script (`code/analysis/rq1_analysis.py`) exits on any blank or invalid label.

[GUIDE] H2c (stock-days): 40 days in one spreadsheet (`H2C_TEMPLATE.xlsx`, `code/carc/h2c_make_sheet.py`), day order shuffled (`random_state=0`); each day shows the seed-0 30 tweets oldest first; three 0–100 integers per day: Divided (how divided the authors are about where the stock is heading; 0 = all lean the same way or nobody takes a side, 100 = evenly split with real support on both sides), Lean (0 clearly bearish, 50 balanced, 100 clearly bullish), Share (percentage of tweets taking a side), worded like the model questions; no price lookup, no AI tools; about 4–5 minutes per day, about 3 hours in total; no model scores or strata shown.

### C.5 Rater Agreement

[GUIDE] E12: Fleiss κ ≈ 0.34, pairwise κ 0.27–0.44; 91 of 100 tweets with a majority of at least 3, 30 unanimous, 9 ties 2-2-1 (rq1 pre-spec §0; rq1.txt does not print κ). Ceiling, each annotator vs the majority of the other four: agree stratum 91%–97%, differ 75%–93%, weighted 91%–96%; 3-class accuracy 0.66–0.78 and macro-F1 0.61–0.70 unweighted (explore_1118.txt line 7).

[GUIDE] H2c: ICC(2,1) 0.15, ICC(2,3) 0.35; pairwise Spearman 0.35, 0.22, −0.05; rater-to-rater MAE 0.266, 0.284, 0.372 (differ days 0.267, 0.193, 0.305; random days 0.265, 0.375, 0.440); mean human Divided 0.367 (0.307 differ, 0.427 random); mean Spearman of one rater with another 0.17 on all 40 days and 0.08 on the random 20 (explore_1117.txt line 18, 25).

### C.6 Leave One Rater Out and Without TSLA

[GUIDE] E12 main comparison with one annotator dropped (each row a different annotator; rq1.txt lines 29–33): n 12, single right 8 vs debate 4, sign p 0.388, permutation p 0.125; n 12, 8 vs 4, 0.388, 0.401; n 11, 7 vs 4, 0.549, 0.074; n 12, 8 vs 4, 0.388, 0.316; n 10, 6 vs 4, 0.754, 0.105. Every version: cannot tell.

[GUIDE] H2c main comparison with one rater dropped (rq1.txt lines 46–48): without rater A −0.212 [−0.363, −0.053], permutation p 0.116, debate closer on 13 of 20 days; without rater B −0.311 [−0.455, −0.149], p 0.003, 15 of 20; without rater C −0.254 [−0.409, −0.089], p 0.070, 14 of 20. The conclusion would depend on one rater, on top of the ICC gate.

[GUIDE] E12 without TSLA (46 tweets; rq1.txt lines 16–27): main comparison n 7 of 11 opposite (human no view 3, no majority 1), single right 3 (43%), debate 4 (57%), sign p 1.000, permutation p 0.426, cannot tell; ceiling agree annotators 88%–100%, single 92%, debate 92%; differ annotators 75%–100%, single 46%, debate 71%; weighted annotators 87%–100%, single 90%, debate 91%; stance filter agreement 66% of 41; Spearman of d with human_d single 0.11 (p 0.482, n 41), debate 0.20 (p 0.271, n 33).

[GUIDE] H2c without TSLA (rq1.txt lines 42–44): differ stratum keeps 3 days, not compared; Spearman with the human mean on the 13 random days both 0.76, direct 0.75, bear only 0.77, bull only 0.79, cases only 0.67, v2 debate 0.65, v2 direct 0.73; on all 16 days 0.82, 0.22, 0.82, 0.78, 0.64, 0.70, 0.17. E17 on the 16 days (MAE / ρ): debate 0.155 / 0.82, direct 0.173 / 0.22, self-debate 0.170 / 0.38, self-critique 0.188 / −0.12.
