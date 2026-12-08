# Group 25 final presentation: answers and tables for Mario (Nov 18)

Hi Mario,

This is the one document to read. It replaces everything I sent before (the Nov 15 reply, the Nov 17 data notes, the separate "data package" and "reply" files).

- **Part A** answers your questions and lists what to know before building the slides (about 10 minutes to read).
- **Part B** has every table you asked for, numbered like your outline (1, 4–9).
- The data files behind the numbers are in the same folder; **`README_data_files.md`** says what each one holds.

**Labels used below:**
- **[pre-registered]**: confirmatory results.
- **[exploratory]**: run for these slides after all confirmatory results, so descriptive only. Scripts: `project/code/analysis/explore_1117.py`, `explore_1118.py`, `explore_1118b/c/d.py`; outputs in `results/explore_111*`.

---

# Part A — Answers and key points

## A1. What's ready, by your outline item

| Your item | Where in Part B | Notes |
|---|---|---|
| 1 Premise (Antweiler & Frank) | §1 | Checked against the paper: 1.5M messages, 45 firms, year 2000, Naive Bayes and SVM. Also gives the source for the "LLMs ≈ 50–53% on direction" line |
| 4 Table 1: Proposal / Midterm / Final pipelines | §4, Table 4.1 | With why each change was made |
| 4 Table 2: tasks, midterm vs final | §4, Table 4.2 | Tweets, stock-days, arms, models, human labelling, extra tests; checked against the midterm slides and plan |
| 5 Q1 results table: debate, no debate, single call, 3 personas | §5, Tables 5.1–5.3 | Split by level: single call and personas exist only at tweet level, no debate only at stock-day level. The daily human correlation is now filled for every arm |
| 5 Like for like: 1 sample vs 1, 3 vs 3 | §5, Table 5.2 | equinxx: 1, 2 and 3 samples. **Top Companies: 1 vs 1 and 3 vs 3** (5.2c), with tokens next to each number |
| 5 MT-Bench-style reporting | §5, Table 5.4 | Position bias: the same input with the order swapped |
| 5–6 Full statistical tables (Antweiler & Frank layout) | §6, Tables 6.1–6.3 | Rows = outcomes (next-day volatility, next-day volume, 5-day volatility), columns = text features, R² on the right, one block per pipeline; the E11 block reproduces the pre-registered numbers |
| 7 Distance from a human, per judge input | §7 | Your three columns (human error, sample stability, change in SPLIT) for each of the 3 raters, two example days, and how often a side concedes |
| 8 The final data | §8a and the data files in this folder | Model scores, regression panels, every tweet's scores, human labels, raw result logs |
| 8 Takeaways, limitations, opportunities ("data is weird? ML model?") | §8b | Limitations split into data, sampling, model, prediction model and humans; opportunities are placeholders for the team |
| 9 Q2 slide | — | Yours (TBD); Tables 6.1–6.3 have the numbers |

The one thing we can't provide is **a single annotator's own stability**. Each rater rated each day once, from one tweet sample, so measuring a rater's stability would mean re-rating the same days from a second sample. §7 shows the distance from each rater instead. Picking one rater would also change the answer depending on who we pick, so the table shows all three.

## A2. Things worth knowing before you build the slides

**Like for like cuts both ways, and depends on the data.**

| Stability (two independent tweet samples) | Debate | No debate | Tokens per reading, debate / no debate |
|---|---:|---:|---|
| equinxx, 1 vs 1 (100 days) | 0.63 | 0.54 | 4,621 / 1,382 |
| equinxx, 3 vs 3 | 0.83 | 0.66 | 13,862 / 4,147 |
| Top Companies, 1 vs 1 (6,282 days) | 0.53 | **0.70** | 4,621 / 1,382 |
| Top Companies, 3 vs 3 (200 days) [exploratory] | 0.71 | **0.89** | 13,958 / 4,174 |

- On equinxx the debate is more stable at equal samples, but at 3.3× the tokens; at equal cost it ties (0.63 vs 0.66).
- On Top Companies no debate is more stable at 1 vs 1 *and* at 3 vs 3 (difference −0.19 [−0.28, −0.10]), so more samples don't close the gap.
- Showing only the equal-samples equinxx version would read as "debate is more stable", so the slide should show calls / tokens next to each number.

**Against the human raters (40 Top Companies days), reading the whole day is what works.**

| Measure of a day's disagreement | Spearman with the 3-rater mean | Mean error vs the 3-rater mean |
|---|---:|---:|
| **Debate, judge reads the whole day (SPLIT)** | **0.55** | **0.20** |
| No debate, judge reads the whole day (SPLIT) | −0.20 | 0.31 |
| Tweet level, counted per day: single call = 3 personas = 3 independent samples [exploratory] | 0.04 | 0.40 |
| Tweet level, debate on each tweet, counted per day [exploratory] | 0.04 | 0.43 |
| Human vs another human (reference) | 0.17 (mean of pairs) | 0.27–0.37 |

- Only 148 of the 1,200 tweets the raters read (12%) take a stance, a median of 3 per day. Single call, personas and samples put all 148 on the same side, which is why their rows are identical.
- Counting bullish vs bearish tweets doesn't track what people see as a divided day, whichever method labels the tweets.
- Human agreement is low (ICC 0.35, below the 0.50 we set in advance), so every human comparison is descriptive, not a verdict.

**Your concession point holds up on the contested days.** Adding the bull or bear case pulls SPLIT down toward where humans put those days (error 0.20 with debate vs 0.46 without). On random days the order flips (0.21 vs 0.16).

**Order barely matters; which tweets are drawn does** (Table 5.4). Swapping the argument or tweet order gives Spearman 0.83–0.88 for SPLIT, and 96.4% of tweet-level debates keep the same side. Same sample in two orders: 0.88; two different samples: 0.53.

## A3. Answers to your questions

### Q1. How is price direction derived?

It isn't — we do not predict price direction. Direction was the original target, but after the TA feedback on Oct 1 we moved to **next-day volatility**, because the literature shows tweet sentiment barely predicts direction. The "LLMs reach about 50–53%" line comes from our literature review: LLMs score 0.48–0.52 on the ACL18 / StockNet benchmark, and StockNet reaches 58.2% only after dropping near-zero moves (midterm report §1). Cite those or drop the number.

### Q2. Metrics, rubrics, guides and prompts for the sentiment / disagreement modules

**Model and run settings:**
- Qwen2.5-14B-Instruct (Q4_K_M, 4-bit), served locally with Ollama on one RTX 4070 Ti.
- Temperature 0; answers forced into a JSON schema `{"score": <0–100>}`; no paid API.
- Prompts were frozen before the Top Companies run (prompt hash recorded in the code).

**Stock-day prompts (E13 / E15)** — `project/code/carc/e13_day_run.py`:
- **Input:** up to 30 randomly sampled tweets for one stock-day, posted between the previous close and the 4 PM close.
- **Bull / bear agents:** "In at most 120 words, make the strongest case that the authors of these tweets expect {ticker} to go up / down. Cite tweets by number and use only what they say. If few or none of the tweets support this side, say so plainly instead of inventing reasons."
- **Judge:** reads the tweets plus both cases ("Check both cases against the tweets themselves"), in both orders (bull first and bear first), averaged. The debate is one round: each agent writes its case without seeing the other's.
- **SPLIT** (disagreement): "Judge the authors, not the stock: how divided are they about where {ticker} is heading? 0 = they all lean the same way, or none of them takes a side; 100 = they are evenly split, with real support on both sides."
- **LEAN** (sentiment): "On balance, do the authors lean bullish or bearish? 0 = clearly bearish, 50 = balanced or no lean, 100 = clearly bullish."
- **No-debate arm:** the same SPLIT and LEAN questions asked straight from the tweets, also in two tweet orders.

**Tweet-level prompts (E11)** — `project/code/carc/pilot_v2.py`, run by `full_run.py`:
- a stance question ("is the author saying, or clearly implying, that the stock will go up or down?");
- a single 0–100 bullish probability;
- three investor personas (day trader, long-term fundamental investor, bank risk analyst), each asked the same question;
- 3 independent samples of the single question at temperature 1 (run on the 40 human-rated days only);
- bull case, bear case, and a judge, in both argument orders.

**Metrics:**
- **Stability (retest reliability):** the Spearman correlation between two readings of the same days from two different random 30-tweet samples.
- **Cost:** tokens per reading.
- **Agreement with human labels:**
  - E12: 100 tweets × 5 annotators, direction accuracy against the majority of the other annotators;
  - H2c: 40 stock-days × 3 raters, intraclass correlation (ICC), with a pass line of 0.50 set in advance.
- All rules and thresholds were written down before each test (pre-specs in `project/topic/`: `2026-10-20-e13-prespec.md`, `2026-10-21-e14-prespec.md`, `2026-10-21-e15-prespec.md`, `2026-10-23-e16-prespec.md`, `2026-10-28-upper-bound-prespec.md`, `2026-11-09-rq1-annotation-prespec.md`).

**Design checks from the pilots** (results summary §5):
- tweets with no stance must not count as disagreement;
- the judge favours the first argument, so we average both orders;
- 7B could not make the SPLIT judgement, so we use 14B;
- a 1–7 scale bunched answers on one value, so we use 0–100.

**Sources for the design:**
- Antweiler & Frank (2004): their agreement index is 1 − √(1 − B²); E11 uses the disagreement part, √(1 − B²);
- Debate or Vote (NeurIPS 2025): why we compare against independent answers at a matched setup;
- The Market's Mirror (2025) and Wang & Zhang (2026): independent personas / stance agents as the prior way to measure disagreement.

**Tokens per stance tweet (the column in your example Table 1).** The tweet-level runs did not log token counts. These are estimates: every prompt and answer is rebuilt from disk, and characters are converted with a fit to the token counts the stock-day runs did log (r = 0.94). Treat them as about ±20%.

| Method | LLM calls per stance tweet | Tokens per stance tweet (≈) |
|---|---:|---:|
| Single LLM call | 1 | 140 |
| 3 investor personas | 3 | 420 |
| 3 independent samples | 3 | 420 |
| Bull–bear–judge (debate) | 4 | 1,310 (9.4× a single call) |
| FinBERT | 0 | 0 |

Every LLM arm also shares one stance check per tweet (≈110 tokens). At stock-day level the logged counts are exact: debate 4,621 vs no debate 1,382 tokens per reading (3.3×).

### Q3. ML model for price and volatility: tuning and testing results

There is no trained ML model and no price model. The volatility forecast is a **linear regression** in the style of the standard HAR (heterogeneous autoregressive) volatility model, estimated by OLS with stock fixed effects and standard errors clustered by day. There are no hyperparameters to tune. The only choices are the controls, and those are fixed in advance.

**How it was tested:**
- **equinxx (2021–22):** fit on the first 70% of days, test on the last 30% (662 / 194 stock-days).
- **Top Companies (2015–19):** a rolling monthly forecast (train on the past, predict the next month; first 12 months training only; 5,030 days scored).
- Significance with Holm correction across the measures tested together.
- An upper bound on what a noise-free measure could add (2,000 trading-day block-bootstrap draws).

**What worked:**
- The market-only baseline explains about half of tomorrow's volatility out of sample.

  | Model | Test R² |
  |---|---:|
  | Today's volatility + stock fixed effects | 0.429 |
  | + VIX + tweet count | 0.438 |
  | + weekly and monthly volatility | 0.495 |

**What didn't work:**
- **FinBERT disagreement:** R² 0.438 → 0.449, with the wrong sign and not significant.
- **The first full test (per-tweet ambiguity averaged per day):** voided; no measure beat 0.495.
- **E11, E13, E15:** disagreement is not significant once sentiment is controlled.
- **Out of sample on Top Companies:** no gain (R² 0.5483 → 0.5485).
- **Upper bound:** at most +0.88% of variance, no more than on shuffled data (0.95%).

**Results per arm**, if useful for a results table. The four arms were not all run at the same level: single call and 3 personas exist only at tweet level (E11, equinxx), and no debate only at stock-day level (E13 / E15). So it works best as two small tables. "Accuracy" only exists against human labels, since our target is a continuous volatility.

**Tweet level (E11, equinxx, 856 stock-days):**

| | Debate | Single call | 3 personas | FinBERT |
|---|---:|---:|---:|---:|
| t, no sentiment control (Holm p) | 2.10 (0.071) | 2.53 (0.035) | 2.62 (0.035) | −0.20 (0.84) |
| t, with sentiment control | 0.70 | 1.70 | 1.72 | −0.06 |
| 70/30 test R² (baseline 0.489) | 0.485 | 0.480 | 0.477 | 0.489 |
| Rolling forecast ΔMSE (negative = worse) | −0.0005 | −0.0008 | −0.0006 | −0.0005 |
| Human direction accuracy (E12) | 94% | 95% | — | — |

**Stock-day level (E15, Top Companies, 6,285 stock-days, pre-registered):**

| | Debate | No debate |
|---|---:|---:|
| t with sentiment control (Holm p) | 1.86 (0.127) | 1.85 (0.130) |
| Out-of-sample R², without → with disagreement | 0.5483 → 0.5485 | 0.5477 → 0.5478 |
| Stability (two tweet samples, 1 vs 1) | 0.53 | 0.70 |
| Stability, 3 vs 3 (200 days) [exploratory] | 0.71 | 0.89 |
| Tokens per reading | 4,621 | 1,382 |
| Upper bound on ΔR² (noise-free) | 0.88% | 0.45% |

### Q4. Feature space

Unit of observation: stock *i* on trading day *t*. Main regression (E15):

```latex
\log\sigma_{i,t+1} = \alpha_i
  + \beta_1 \log\sigma_{i,t} + \beta_2 \overline{\log\sigma}_{i,t-4:t} + \beta_3 \overline{\log\sigma}_{i,t-21:t}
  + \beta_4 \log \mathrm{VIX}_t + \beta_5 \log(1+N_{i,t})
  + \beta_6\,\mathrm{Earn}_{i,t} + \beta_7\,\mathrm{Earn}_{i,t+1}
  + \beta_8\,\mathrm{LEAN}_{i,t} + \beta_9\,|\mathrm{LEAN}_{i,t}|
  + \gamma\,\mathrm{SPLIT}^{\mathrm{abn}}_{i,t} + \varepsilon_{i,t+1}
```

H₀: γ = 0 (two-sided t-test, Holm-corrected across the two measures tested together). E13 is the same regression without |LEAN|; the v2 measure in E15 also adds STANCE (the share of tweets that take a side). E11 replaces SPLIT with the tweet-level Antweiler–Frank index and LEAN with net bullishness B.

| Feature | Definition | Source |
|---|---|---|
| y = log σ(t+1) | log Parkinson volatility next day, σ = √((ln(High/Low))² / (4 ln 2)) | Yahoo Finance prices |
| α_i | stock fixed effect | — |
| log σ(t), weekly, monthly | today's log volatility and its 5- and 22-day averages (HAR terms) | prices |
| log VIX | CBOE Volatility Index, same day | Yahoo Finance |
| log(1 + N) | number of kept tweets that stock-day | tweets |
| Earn(t), Earn(t+1) | earnings-reaction day today / tomorrow | earnings dates |
| LEAN, \|LEAN\| | judge's bullish–bearish rating and its one-sidedness | LLM |
| SPLIT^abn | judge's "how divided" rating minus the stock's own average over the previous ≤ 22 sample days (past data only) | LLM |

SPLIT and LEAN are z-scored on the sample they are tested on.

**Three real observations** (equinxx panel, `project/code/analysis/results/e13_qwen2.5-14b-instruct-q4_K_M_stockday.csv`; SPLIT and LEAN in z-scores):

| | AMD 2022-08-23 | META 2022-02-10 | TSLA 2022-03-18 |
|---|---:|---:|---:|
| Train / test | test | train | train |
| High / Low | 94.44 / 92.11 | 235.00 / 226.70 | 302.62 / 289.13 |
| Parkinson σ today | 0.0150 | 0.0216 | 0.0274 |
| log σ today | −4.20 | −3.84 | −3.60 |
| **y = log σ tomorrow** | **−4.12** | **−3.47** | **−3.76** |
| log σ, 5-day / 22-day avg | −3.90 / −3.78 | −3.55 / −3.83 | −3.43 / −3.39 |
| log VIX | 3.18 | 3.17 | 3.17 |
| Kept tweets (N) | 10 | 11 | 86 |
| Earnings today / tomorrow | 0 / 0 | 0 / 0 | 0 / 0 |
| LEAN (debate) | −0.25 | +0.24 | +0.43 |
| SPLIT (debate) | −0.30 | −0.18 | −0.07 |
| SPLIT^abn (debate) | −0.05 | +0.09 | −1.12 |
| SPLIT (no debate) | −0.43 | +0.06 | +1.03 |

### Q5. Is there a paper behind "division vs. volatility"?

Yes, but the link is a **hypothesis we test**, not an established law:

- **Antweiler & Frank (2004), *Journal of Finance*, "Is All That Talk Just Noise?"** classified 1.5M Yahoo! Finance and Raging Bull messages on 45 large firms (year 2000) as buy / hold / sell with Naive Bayes and SVM. Message activity predicts volume and volatility; trading falls as agreement rises, i.e. disagreement goes with trading. This is the paper to cite; our E11 index is the disagreement part of their agreement index.
- **Supporting work:**
  - Checkley et al. (2017): volatility and volume are more predictable from sentiment than returns are;
  - The Market's Mirror (2025) and Wang & Zhang (2026): LLM-measured disagreement predicts trading volume;
  - Cheng, Hu & Li (2026), "When Machines Disagree": disagreement across 6 LLM providers goes with lower future returns and higher volume.
- **Our contribution** is to test whether the debate-measured disagreement predicts *volatility* beyond sentiment. Answer: no.

### Q6. Why 30 tweets per stock-day?

- **It fits the context window.** The model runs on a 12 GB GPU with a 4,096-token context. 30 tweets ≈ 1,600 tokens; the judge's prompt with both cases ≈ 2,200 (2,947 at most).
- **On equinxx it is usually every tweet.** The median day has about 15 tweets, and on about three days in four the model read all of them.
- **The raters read the same tweets,** so 30 also kept the human study to about 3 hours per rater.
- **On Top Companies it is about 7% of a day** (median 402 tweets). We kept 30 to match the pre-registered design. The noise-corrected upper bound says reading every tweet would add at most 0.6% R² (the VIX alone adds 1.2%), so the sample size limits stability but doesn't explain the null result.

### Q7. Are the two retest samples really different tweets?

- Each sample is 30 tweets **drawn without replacement**.
- **Days with 30 or fewer tweets are never retested.** The model reads them once, in full, and they are not in any stability number.
- The two samples of a retest day are independent draws, so they can share tweets:
  - **Top Companies:** 8% on average (median 402 tweets a day), so its stability is effectively on independent samples.
  - **equinxx:** 37% (median 93 tweets).
- We re-checked equinxx on the 54 days with the least overlap. At 3 vs 3, debate goes from 0.83 to **0.84** and no debate from 0.66 to **0.55**. Overlap had flattered no debate, so **the debate's lead on equinxx holds, and grows**. These are small samples with wide intervals.
- Suggested one-line footnote for the stability slide: *"Retest uses days with more than 30 tweets; the two samples are independent draws and share 8% of tweets on Top Companies, 37% on equinxx."*

## A4. About the slides

The focus of our first version was only two things: show the results as concretely and completely as we could, and follow the rubric item by item. It was not meant to be the final shape for a 5-minute talk.

If the content is complete, please feel free to reorder, cut, merge and re-template the slides however you like, into whatever form you find best for presenting. Anything you cut can stay as backup slides for Q&A. If something you'd want to say isn't covered, or a result isn't backed well enough, let me know and I'll fill it in.

Two small notes:
- If you reuse the pipeline figure from your first mock-up: it shows the midterm measure (d = 1 − |2c − 1|), which we replaced after the first full run. The current pipeline has the judge rate the whole stock-day (SPLIT for disagreement, LEAN for sentiment).
- For the new citations on the "Why debate" mock-up (Zhang & Wei 2026, Ma et al. 2025, Smit et al. 2024), could you send the full references so we can check the numbers before they go on a slide?

Can you have the slides in the shared deck (and on Brightspace) by **Wed 4:00 PM**? The first slide needs to say "Team 25".


---

# Part B — Tables, numbered like your outline

## 1. Premise (Antweiler & Frank 2004)

Antweiler & Frank, "Is All That Talk Just Noise? The Information Content of Internet Stock Message Boards", *Journal of Finance* 59(3), 2004. The details below were checked on Nov 18 against the authors' working-paper version (Jan 2002, wernerantweiler.ca/public/noise-a.pdf):
- More than 1.5M messages from Yahoo! Finance and Raging Bull, **year 2000**, on **45 large firms**: the 30 Dow Jones Industrial Average firms ("old economy") and the 15 Dow Jones Internet Index firms ("new economy").
- Each message is classified as buy / hold / sell with **Naive Bayes and a Support Vector Machine**; hold messages are ignored in the indices.
- They ask whether talk moves the market or the market moves talk.
- **Findings:** message activity predicts volatility; disagreement among messages goes with trading volume. Their agreement index is A = 1 − √(1 − B²), B = (bullish − bearish) / (bullish + bearish); our E11 disagreement index is the other part, √(1 − B²) = 1 − A (0 = everyone on one side, 1 = an even split).
- On days without messages they set agreement to 0, i.e. full disagreement ("latent disagreement"). E11 instead leaves it undefined on days with no stance tweet and adds a no-stance indicator to the regression.
- **Motivating gap for us:** their classifiers are pre-LLM (Naive Bayes, SVM). We ask whether an LLM, and a bull–bear debate in particular, measures the same disagreement better, and whether it predicts next-day volatility.

The "LLMs reach about 50–53% on next-day direction" line comes from our literature review:
- LLMs score 0.48–0.52 on the ACL18 / StockNet benchmark;
- StockNet reaches 58.2% only after dropping near-zero moves.

Cite those sources (midterm report §1, related work) or drop the number.

---

## 4. Progress since the midterm

### Table 4.1 — the pipeline at each stage

| | **Proposal (Sep 10)** | **Midterm (Oct 20)** | **Final (Nov 19)** |
|---|---|---|---|
| Goal | next-day **price direction** | next-day **volatility**: RQ1 measurement, RQ2 prediction | same two RQs, answered |
| Input | equinxx stock tweets | ≤ 20 tweets per stock-day, before the close | ≤ 30 tweets per stock-day (day-level); every kept tweet (tweet-level) |
| Model | paid API LLM (budget $150–250) | Qwen2.5-7B, 4-/8-bit, local | Qwen2.5-14B-Instruct, 4-bit, local (one RTX 4070 Ti); no paid API |
| Measurement | bull/bear agents debate each tweet → sentiment label | per tweet: bull case + bear case → judge gives c = P(bullish) → ambiguity d = 1 − \|2c − 1\| → daily mean D | **(a) tweet level:** each stance tweet's side from debate / single call / 3 personas / FinBERT → Antweiler–Frank index per day. **(b) day level:** bull case + bear case on the whole day (one round) → judge rates SPLIT (how divided) and LEAN (bullish–bearish), both argument orders |
| Prediction | price direction from sentiment | σ(t+1) ~ σ(t) + VIX + γ·D | log σ(t+1) ~ stock FE + log σ (1/5/22 days) + log VIX + log tweets + earnings + **sentiment (LEAN / B)** + γ·disagreement; Holm-corrected; out-of-sample |
| Data | equinxx (Kaggle) | equinxx, 6 tickers, 856 stock-days | equinxx (1,249 stock-days) **+ Top Companies 2015–19 (6,285 stock-days, pre-registered)** |
| Status | plan only; no citations (related work 0.5/3, novelty 1/5) | pilots, baseline, data clean-up | all experiments done |

**Why it changed:**
- **Proposal → midterm (TA, Oct 1 and Oct 14):** tweet sentiment barely predicts direction, so improvements in sentiment classification can't show up downstream. The target moved to volatility, where finance work documents a disagreement link. Related work and novelty were rebuilt around LLM-agent disagreement papers.
- **Midterm → final (after the first full run):** the midterm measure averaged how *ambiguous each tweet* is, which is not the same as *investors who disagree*. Two strongly bullish and two strongly bearish tweets give D = 0.1, yet investors are maximally split; four ambiguous tweets give D ≈ 1. That first full test (24,421 tweets) was voided: no measure beat the baseline (test R² 0.495), and D did not even track today's volatility (ρ = −0.04). The fix was a judge that rates the whole day directly (SPLIT), with sentiment (LEAN) as an explicit control.

### Table 4.2 — tasks completed

| Task | Midterm (Oct 20) | Final (Nov 19) |
|---|---|---|
| Tweets scored by the LLM | pilots: 50 (7B, cluster), 200 (7B 4-bit), 500 (7B 8-bit and 14B 4-bit) | **49,923** tweets, every kept equinxx tweet (E11, 95,363 calls); first full run 24,421 tweets (voided); day level: 1,249 equinxx and **6,285** Top Companies stock-days × 30 tweets (E15: 177,083 calls, ~31.5 h) |
| Stock-days | 856 usable (≥ 10 tweets) found by data profiling; 60-day pre-check | 856 (E11), 1,249 (E13), 6,285 (E15) |
| Arms | debate on the 200-tweet pilot; single call; 3 personas and 3 independent samples in a 50-tweet pilot; FinBERT on all tweets | **tweet level:** debate, single call, 3 personas, FinBERT, on all tweets. **Day level:** debate, no debate. **Ablation (E16):** bull case only, bear case only, cases only |
| Model | 7B for the pilots; 14B tried on 500 tweets | 14B for everything (7B could not make the SPLIT judgement) |
| Baseline | market-only R² 0.43 → 0.44 → 0.50; FinBERT adds nothing | same, plus rolling out-of-sample forecasts and Holm correction |
| Validity checks | order swap ρ 0.81 (7B); debate overturns the single call on 26% of tweets; only ~1 in 5 tweets takes a stance | order swap 0.93 (14B); stance filter; 7B vs 14B; shuffled-target checks of every analysis before the real run |
| Human labelling | sheet ready, not done | **E12:** 100 tweets × 5 annotators. **H2c:** 40 stock-days × 3 raters. Rules fixed in advance; permutation test added after a shuffled-label check |
| Additional testing | — | E14 (more stable v2 measure), **E15 (new dataset, pre-registered)**, E16 (which part of the debate matters), cost per reading, error analysis, noise-corrected upper bound |
| Midterm plan item 4 (context ablation) | planned | dropped for time |

---

## 5. Q1 results — does debate help? [table for the main results]

### Stability, defined

```latex
\text{Stability} = \rho_{\text{Spearman}}\big(X_d^{(A)},\, X_d^{(B)}\big)_{d=1..D}
```

The same days are measured twice from two independent random tweet samples A and B; 1 = same ranking of days both times. Split-half version: ρ_full = 2ρ / (1 + ρ).

### Table 5.1 — tweet-level arms (E11 / E12, equinxx, 49,923 tweets, 856 stock-days), one sample each

| Method | LLM calls per stance tweet | Tokens per stance tweet (≈, estimated) | Day-level stability (split-half → full) [exploratory] | Human direction accuracy, population-weighted [pre-registered] | Human macro-F1, 100-tweet sample (unweighted) [exploratory] | Daily human correlation (H2c) |
|---|---:|---:|---:|---:|---:|---|
| Single LLM call | 1 | ≈140 | 0.45 | **95%** | 0.46 | 0.04 ‡ |
| 3 investor personas | 3 | ≈420 | 0.44 | — | — (scores not linked to the annotated tweets) | 0.04 ‡ |
| 3 independent samples (T = 1) | 3 | ≈420 | — (not run on equinxx; 50-tweet pilot: 49 of 50 tweets nearly identical) | — | — | 0.04 ‡ |
| **Bull–bear–judge (debate)** | 4 | ≈1,310 (9.4× single) | 0.42 | **94%** | 0.47 | tweet level 0.04 ‡; day level 0.55 (Table 5.3) |
| FinBERT (no LLM) | 0 | 0 | 0.37 | — | — | — |
| Annotators (reference) | — | — | — | 91–96% | 0.61–0.70 | 0.17 (human vs human) |

Notes:
- **Stability** is that of the day's disagreement (Antweiler–Frank index) when each day's tweets are split in half; 50 random splits, about 590 days.
- **Human accuracy** is scored against the majority of the *other* annotators, weighted back to all stance tweets.
- **Macro-F1** (bullish / bearish / no view) is unweighted on the 100 annotated tweets, which over-represent the 40 tweets where single call and debate disagree; that is why it is low.
- Head to head on the 15 tweets with opposite answers: single call 11, debate 4, p = 0.63.
- **Tokens are estimated:** the tweet-level runs did not log token counts. The estimate rebuilds every E11 prompt and answer from disk and converts characters to tokens with a fit to the token counts the stock-day runs did log (r = 0.94); treat it as ±20%. Every arm also shares one stance check per tweet (≈110 tokens). Source: `results/tweet_tokens_estimate.txt`.
- **‡ Daily human correlation, tweet-level arms [exploratory, run Nov 18]:** every tweet-level arm was run on the 1,200 tweets the H2c raters read (40 Top Companies days × 30 tweets), same model, prompts and decoding as E11. Each arm's daily Antweiler–Frank disagreement is correlated (Spearman) with the 3-rater mean of "how divided". Source: `results/explore_1118b.txt`.
  - Only **148 of 1,200 tweets (12%)** take a stance (23% on equinxx): a median of **3 stance tweets per day**. The daily index is therefore very coarse: it is above 0 on only 15–18 of the 40 days.
  - **Single call, 3 personas and 3 independent samples give the same side on all 148 tweets**, so their daily index is identical (ρ = 0.04, MAE 0.40 vs the 3-rater mean). The tweet-level debate changes the side on 5% of tweets, which also gives ρ = 0.04 (MAE 0.43).
  - Measuring disagreement inside each tweet instead (the spread of the 3 personas' or 3 samples' answers) gives ρ = 0.15 and 0.13.
  - **Reading the whole day works much better:** the day-level debate SPLIT gives ρ = 0.55 (MAE 0.20) on the same days, against −0.20 for no debate. Human vs human is 0.17 on average.
  - **Takeaway:** counting bullish and bearish tweets, whichever arm labels them, does not track what humans see as a divided day on this data. The judge reading all 30 tweets together does.

### Table 5.2 — day-level arms, like for like

Day level is where the debate reads a whole stock-day.

**(a) equinxx, 100 days** (`results/cost_reliability.txt`; one argument order per sample):

| Samples per reading | Debate: calls / tokens | **Debate stability** | No debate: calls / tokens | **No-debate stability** |
|---:|---|---:|---|---:|
| 1 | 3 / 4,621 | 0.63 | 1 / 1,382 | 0.54 |
| 2 | 6 / 9,241 | 0.76 | 2 / 2,765 | 0.61 |
| 3 | 9 / 13,862 | 0.83 | 3 / 4,147 | 0.66 |

- **Tweet overlap between samples [exploratory, checked Nov 18]** (`results/explore_1118c.txt`):
  - Every sample is 30 tweets drawn without replacement, and only days with more than 30 tweets are retested. Days with 30 or fewer are read once, in full, and are not in any stability number.
  - The two samples of a day are independent draws, so they can share tweets. On these 100 equinxx days (median 93 tweets) two single samples share **37%** on average. On Top Companies (median 402 tweets) they share **8%**, so Top Companies' stability is effectively on independent samples.
  - Overlap inflates **no debate** more than debate. Restricted to the 54 days with the least overlap (≤ 30%, median 136 tweets), 3 vs 3 gives:

    | Days | Debate | No debate |
    |---|---:|---:|
    | All 100 days | 0.83 | 0.66 |
    | 54 lowest-overlap days | 0.84 [0.74, 0.90] | 0.55 [0.28, 0.76] |

    1 vs 1 on the same 54 days: 0.57 vs 0.43.
  - **Takeaway:** on equinxx the debate's stability lead holds, and is larger once overlap is removed. These are small samples with wide intervals, and low-overlap days are also the busier days.

**(b) Top Companies, 6,282 days, 1 sample each:**

| Arm | Calls / tokens | Stability | As used in the regression | TSLA only |
|---|---|---:|---:|---:|
| Debate | 3 / 4,621 | 0.53 | 0.24 | 0.21 |
| No debate | 1 / 1,382 | **0.70** | 0.33 | 0.56 |

**(c) Top Companies, 200 days, 1 vs 1 and 3 vs 3 [exploratory, run Nov 18]** (`results/explore_1118b.txt`). These are E16's 200 days, all with > 30 tweets. Each day has 6 independent 30-tweet samples (3 new ones were drawn for this), one argument / tweet order per sample.

| Samples per reading | Debate: calls / tokens | **Debate stability** | No debate: calls / tokens | **No-debate stability** |
|---:|---|---:|---|---:|
| 1 | 3 / 4,653 | 0.51 | 1 / 1,391 | **0.79** |
| 3 | 9 / 13,958 | 0.71 [0.62, 0.78] | 3 / 4,174 | **0.89** [0.85, 0.93] |

- 1 vs 1 is the mean of the 9 cross pairs. Brackets are 95% bootstrap intervals over days.
- **Debate minus no debate, 3 vs 3: −0.19 [−0.28, −0.10].**
- At equal cost (≈4,200–4,650 tokens), debate 1 sample = 0.51 vs no debate 3 samples = 0.89.

How to say it, honestly:
- **1 vs 1 and 3 vs 3 on equinxx:** the debate is more stable, at 3.3× the tokens. Removing tweet overlap does not change this; it lowers no debate more than debate.
- **Same cost on equinxx** (3 calls each): 0.63 vs 0.66, a tie.
- **1 vs 1 on the larger Top Companies set:** no debate is more stable (0.70 vs 0.53).
- **3 vs 3 on Top Companies (200 days):** no debate is still more stable (0.89 vs 0.71), so more samples do not close the gap there.
- So the debate's stability advantage depends on the dataset, and it is never free.

### Table 5.3 — human agreement at day level (H2c, 40 Top Companies days)

| | Spearman with the 3-rater mean | Mean absolute error vs the 3-rater mean |
|---|---:|---:|
| Debate (judge reads the whole day) | 0.55 | 0.20 |
| No debate (judge reads the whole day) | −0.20 | 0.31 |
| Tweet level, counted per day (single call = 3 personas = 3 samples) [run Nov 18] | 0.04 | 0.40 |
| Tweet level, debate on each tweet, counted per day [run Nov 18] | 0.04 | 0.43 |
| Human vs another human (reference) | 0.17 (mean of pairs) | 0.27–0.37 (pairs) |

Raters agree poorly (ICC 0.35 < 0.50), so by the rule set in advance this is not a verdict. See §7 for the full breakdown. Tweet-level rows: only 12% of these 1,200 tweets take a stance (median 3 per day), and single call, personas and samples put all 148 on the same side (`results/explore_1118b.txt`).

### Table 5.4 — position bias: same input, order swapped (MT-Bench style) [exploratory]

MT-Bench ("Judging LLM-as-a-Judge") checks whether a judge's answer changes when the two answers swap places. Ours: swap which case the judge reads first (debate) or the order of the tweets (no debate). Source: `results/explore_1118d.txt`.

| Data | Measure | n | Spearman, order A vs B | Mean shift B − A | Mean \|A − B\| |
|---|---|---:|---:|---:|---:|
| E11 equinxx, tweet level | debate P(bullish), bull case first vs bear case first | 11,723 tweets | same side 96.4% | −0.022 | 0.038 |
| E13 equinxx, day level | debate SPLIT, bull first vs bear first | 1,249 days | 0.88 | +0.030 | 0.050 |
| | no-debate SPLIT, oldest first vs newest first | 1,249 | 0.83 | +0.014 | 0.068 |
| E15 Top Companies, day level | debate SPLIT | 6,285 | 0.88 | +0.026 | 0.057 |
| | no-debate SPLIT | 6,285 | 0.87 | +0.006 | 0.049 |

- Order matters little for either method: 0.83–0.88 for SPLIT, 0.88–0.97 for LEAN.
- The debate judge rates a day slightly more divided when the bear case comes first (+0.03). Every debate score averages both orders, which cancels this.
- So the instability in Table 5.2 comes from **which tweets are drawn**, not from order. Same sample, two orders: 0.88; two different samples: 0.53.

---

## 6. Q2 results — does disagreement predict volatility? (Antweiler & Frank Table 9 layout)

Rows = outcomes; columns = text features; R² on the right; one block per measurement pipeline. Coefficient (t). Stock fixed effects; standard errors clustered by day; text features z-scored.

### Table 6.1 — day level, E13, equinxx, 1,249 stock-days

| Pipeline | Outcome | log(1 + tweets) | Bullishness (LEAN) | **Disagreement (SPLIT)** | R² |
|---|---|---|---|---|---:|
| **Bull–bear–judge (debate)** | next-day log volatility | +0.029 (1.10) | −0.031 (−2.25) | **+0.012 (1.08)** | 0.598 |
| | next-day log volume | −0.003 (−0.16) | −0.007 (−0.69) | +0.008 (0.94) | 0.764 |
| | mean log volatility, next 5 days | +0.030 (1.69) | −0.022 (−2.66) | +0.008 (1.14) | 0.766 |
| **Judge only (no debate)** | next-day log volatility | +0.033 (1.23) | −0.025 (−1.40) | **+0.006 (0.39)** | 0.596 |
| | next-day log volume | −0.005 (−0.28) | +0.002 (0.19) | +0.020 (1.82) | 0.765 |
| | mean log volatility, next 5 days | +0.027 (1.48) | −0.008 (−0.78) | +0.021 (2.44) | 0.766 |

Controls not shown:
- today's log σ and its 5- and 22-day means;
- log VIX;
- earnings today / tomorrow;
- volume rows also control today's log volume and its 5- and 22-day means.

Market-only R² for next-day volatility: 0.5945.

### Table 6.2 — tweet level, E11, equinxx, 856 stock-days (reproduces the pre-registered E11 numbers)

| Pipeline | Outcome | log(1 + tweets) | Bullishness (B) | **Disagreement (AF)** | R² |
|---|---|---|---|---|---:|
| **Bull–bear–judge (debate)** | next-day log volatility | −0.024 (−0.35) | −0.029 (−2.09) | **+0.010 (0.70)** | 0.561 |
| | next-day log volume | −0.018 (−0.37) | −0.001 (−0.13) | +0.012 (1.06) | 0.738 |
| | mean log volatility, next 5 days | +0.083 (2.12) | +0.002 (0.23) | +0.005 (0.55) | 0.745 |
| **Single LLM call** | next-day log volatility | −0.022 (−0.32) | −0.015 (−1.09) | **+0.022 (1.70)** | 0.560 |
| | next-day log volume | −0.018 (−0.36) | +0.005 (0.49) | +0.017 (1.54) | 0.738 |
| | mean log volatility, next 5 days | +0.085 (2.20) | +0.008 (0.91) | +0.011 (1.14) | 0.745 |
| **3 investor personas** | next-day log volatility | −0.022 (−0.33) | −0.017 (−1.23) | **+0.023 (1.72)** | 0.561 |
| | next-day log volume | −0.018 (−0.37) | +0.004 (0.35) | +0.016 (1.41) | 0.738 |
| | mean log volatility, next 5 days | +0.085 (2.19) | +0.007 (0.85) | +0.011 (1.14) | 0.745 |
| **FinBERT** | next-day log volatility | −0.019 (−0.29) | −0.017 (−1.20) | **−0.001 (−0.06)** | 0.558 |
| | next-day log volume | −0.021 (−0.44) | −0.001 (−0.10) | −0.001 (−0.10) | 0.737 |
| | mean log volatility, next 5 days | +0.078 (2.03) | +0.003 (0.25) | +0.011 (1.20) | 0.746 |

Without the bullishness control (the pre-registered main test), the disagreement t for next-day volatility is:

| Arm | t (Holm p) |
|---|---|
| Debate | 2.10 (0.071) |
| Single call | 2.53 (0.035) |
| 3 personas | 2.62 (0.035) |
| FinBERT | −0.20 (0.84) |

### Table 6.3 — confirmation on new data, E15, Top Companies, 6,285 stock-days [pre-registered]

| Pipeline | Disagreement t, with sentiment (Holm p) | Without sentiment | Out-of-sample R², without → with disagreement | Noise-free upper bound |
|---|---:|---:|---|---:|
| Debate | 1.86 (0.127) | 4.18 | 0.5483 → 0.5485 | 0.88% |
| No debate | 1.85 (0.130) | — | 0.5477 → 0.5478 | 0.45% |

Reference points:
- VIX alone adds 1.16% of variance;
- the same upper bound on shuffled data (no effect by construction) is 0.95%.

**Reading for the slide:**
- Across every pipeline and both datasets, disagreement is significant only when sentiment is left out.
- With sentiment in the model it is not, and it never improves out-of-sample forecasts.
- The debate pipeline is no better than the simpler ones.

---

## 7. Where does instability come from? Distance from a human [exploratory]

H2c: 40 Top Companies stock-days, each read by 3 raters (anonymised A/B/C) on the same 30 tweets the model read. Human rating and model SPLIT are both on 0–1. Error = mean |model − human| (lower = closer).

| Judge input | Human error vs Rater A | vs Rater B | vs Rater C | vs 3-rater mean | Spearman vs mean | Mean SPLIT | Change in SPLIT vs tweets only | Sample stability (E16, 200 days) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tweets only (no debate) | 0.344 | 0.342 | 0.438 | 0.309 | −0.20 | 0.64 | reference | **0.79** |
| Tweets + bull case | 0.219 | 0.263 | 0.303 | 0.180 | 0.35 | 0.35 | −0.29 | 0.53 |
| Tweets + bear case | 0.216 | 0.243 | 0.300 | **0.176** | 0.39 | 0.27 | −0.37 | 0.55 |
| Tweets + both (debate) | **0.213** | **0.235** | 0.327 | 0.203 | **0.55** | 0.32 | −0.32 | 0.52 |
| Cases only, no tweets | 0.379 | 0.295 | 0.422 | 0.326 | 0.11 | 0.59 | −0.05 | 0.58 |
| *Human vs another human* | *pairs 0.266, 0.284, 0.372* | | | | | *0.37 (human mean)* | | |

Split by how the days were picked:

| | 20 contested days (chosen where debate and no debate differ most) | 20 random days |
|---|---|---|
| Error vs 3-rater mean: tweets only / bull / bear / both / cases only | 0.463 / 0.183 / **0.121** / 0.195 / 0.446 | **0.156** / 0.178 / 0.232 / 0.212 / 0.207 |
| Mean SPLIT shift vs tweets only (bull / bear / both / cases only) | −0.42 / −0.51 / −0.53 / −0.03 | −0.15 / −0.22 / −0.11 / −0.08 |
| Mean human rating | 0.31 | 0.43 |

What this says (for Mario's question "does debate move the score closer to or further from a human?"):
1. **Adding any case pulls SPLIT down** by about 0.3 overall (0.5 on contested days), toward where humans put these days.
2. **On the contested days**, which are mostly strongly bearish and where the bull side gives up, the debate is much closer to humans than no debate (error 0.20 vs 0.46). The concession is *useful* there: humans also rate those days as not very divided. That supports your point that conceding is information, not just noise.
3. **On random days the order flips:** tweets only is closest (0.156) and the debate is further away (0.212).
4. **A single annotator's own "stability" cannot be measured with the data we have.** Each rater rated each day once, from one tweet sample; it would need a rater to re-rate the same days from a second sample, and that cannot be done before the deadline. The table therefore shows distance from each rater instead.
5. **A single person is not a steadier yardstick.** Rater C is far from every model condition, and raters differ from each other by 0.27–0.37, about as much as the models differ from them. Choosing one annotator would change the answer depending on whom we pick, so show all three or the mean. The pre-registered rule (ICC 0.35 < 0.50) still says no formal verdict.

**How often concession happens, and whether it drives SPLIT** (all 6,285 Top Companies days, results summary §11.3):

| Days | n | Debate SPLIT | No-debate SPLIT | Bull side concedes | Bear side concedes |
|---|---:|---:|---:|---:|---:|
| Strongly bearish (LEAN < −0.5) | 729 | 0.37 | 0.59 | 88% | 1% |
| Neutral (\|LEAN\| < 0.2) | 1,042 | 0.46 | 0.44 | 16% | 30% |
| Strongly bullish (LEAN > 0.5) | 733 | 0.10 | 0.31 | 1% | 73% |

When the bear side concedes, debate SPLIT averages 0.15 vs 0.40 when it does not (E16). So concession is frequent on one-sided days and it is the main driver of the debate's lower scores.

**Example days** (largest gaps; human = 3-rater mean):

| Day | Picked as | Debate SPLIT | No-debate SPLIT | Human |
|---|---|---:|---:|---:|
| AAPL 2019-01-03 | contested | 0.05 | 0.85 | 0.10 |
| TSLA 2018-03-29 | contested | 0.30 | 0.85 | 0.83 |

On AAPL 2019-01-03 the debate is close to the humans; on TSLA 2018-03-29 it is far from them. Tweets for each day: `project/code/carc/results/2026-10-21-e15-qwen2.5-14b-instruct-q4_K_M/e15_days.jsonl` (sample s0 is the one the raters read).

---

## 8a. The final data behind these tables

Everything is in this folder; `README_data_files.md` lists each file. It includes:
- the human annotation data (per-annotator labels, the sheets and the keys), shared with the team's agreement;
- the stock-day panels and per-day model scores for E13, E15 and E16;
- every tweet's scores for E11;
- the raw result logs.

---

## 8b. Takeaways, limitations and opportunities (updated with the Nov 18 runs)

**Takeaways**
1. **Q1, does debate help measure disagreement?**
   - At tweet level: no. It agrees with the single call on direction (96.6%) and is no more accurate against people (94% vs 95%) at about 9× the tokens.
   - At day level against people (40 days): the debate is closer (ρ 0.55 vs −0.20, error 0.20 vs 0.31), mostly on the contested days where one side concedes. Raters agree poorly (ICC 0.35), so this is descriptive.
   - Stability depends on the data: on equinxx the debate is more stable; on Top Companies it is less stable even with 3 samples each (0.71 vs 0.89). It is never free (3.3× tokens).
2. **Q2, does disagreement predict next-day volatility?** No, once sentiment is controlled: E11, E13, and the pre-registered E15 (t 1.86, Holm p 0.13; out-of-sample R² 0.548 → 0.549). Even a noise-free measure would add at most 0.9% (the VIX alone adds 1.2%).
3. **What carries the debate's day-level score** is concession: a case alone does as well as both cases, and a bull or bear side giving up drives SPLIT down (§7).
4. **Counting bullish vs bearish tweets doesn't capture what people see as a divided day** (ρ 0.04 for every tweet-level method, Table 5.3). Reading the day as a whole does better.

**Limitations** (Mario's notes: "data is weird? ML model?")
- **Data.**
  - The crowd is one-sided: 92.5% of stance tweets are bullish, and 71% of equinxx stock-days have only one direction, so "disagreement" mostly means bearish voices showed up.
  - Few tweets take a stance (23% on equinxx, 12% on the H2c Top Companies days).
  - equinxx is TSLA-heavy.
- **Sampling.** 30 tweets per day: all tweets on most equinxx days, but about 7% of a Top Companies day, so sampling noise limits stability. Retest samples overlap 37% on equinxx (8% on Top Companies), which flatters equinxx no-debate stability.
- **Model.** One 4-bit 14B model family (Qwen2.5), run locally; one-round debate (no rebuttal).
- **Prediction model.** Linear HAR-style regression with stock fixed effects; no non-linear model was tried.
- **Humans.** Small studies (100 tweets, 40 days, 3 raters), low agreement; one rating per rater per day, so a single annotator's stability can't be measured.

**Opportunities** (placeholders; the team decides)
- A multi-round debate where each side answers the other.
- Data with more balanced views (other forums, sell-off periods).
- Larger and different model families, more stocks.
- A day-level disagreement definition people agree on, and a larger human study with repeat ratings.
- Reading all of a day's tweets with a long-context model (the bound says this won't rescue Q2, but it would remove the sampling noise from Q1).

---

## 9. Q2 slide

Left to Mario (TBD). Tables 6.1–6.3 hold the numbers for it.

Thanks again,
Haosen
