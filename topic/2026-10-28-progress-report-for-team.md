# Group 25 — Progress Report (as of Oct 28)

*From Haosen. Where the project stands after the midterm, what we found, and what is left before the final presentation and report. This is background, not report text: when you write a section of the final report, please write it in your own words (course AI policy). Every number here is exact and comes from the files listed at the end.*

---

## 1. Status at a glance

| Area | Status |
|---|---|
| Midterm presentation (Oct 20) and midterm report (Oct 27) | ✅ done — thanks, everyone |
| Data: Twitter dataset 2021–22 (6 stocks) + a second, independent dataset 2015–19 (5 stocks) | ✅ cleaned and checked |
| Volatility prediction (RQ2): every main test, on both datasets | ✅ **done** — result: no predictive value (§3) |
| Robustness checks (per stock, without TSLA, trading volume, 5-day volatility, monthly rolling forecasts) | ✅ done |
| Measurement analysis: reliability, cost, debate ablation, error analysis | ✅ done |
| Upper bound (the milestone the TA asked for) | ✅ done (§3.5) |
| **Human labels (RQ1): does debate match human judgment better?** | 🔴 **not started — the only experiment left; needs your help (separate message)** |
| Final presentation (Nov 19 – Dec 3) | ⏳ slot sign-up not open yet |
| Final report (Dec 15, 6:30 PM — no late days) | ⏳ writing starts once the labels are in |

**One-sentence summary:** across two datasets and four pre-registered tests, AI-measured disagreement on Twitter does **not** predict next-day volatility beyond past volatility and overall sentiment; debate does **not** make the measurement more stable and costs 3.3× more; the one open question is whether debate measures disagreement **more the way humans see it** — that is what the human labels will answer.

---

## 2. What we measure (quick refresher)

Since the midterm, the main measure works at the level of a **stock-day** (one stock on one trading day), not one tweet at a time. The model reads 30 tweets from that day and answers three questions, each on a 0–100 scale:

| Name | Question | Used as |
|---|---|---|
| **SPLIT** | How divided are the authors about where the stock is heading? | the disagreement measure |
| **LEAN** | On balance, do they lean bullish or bearish? | sentiment control |
| **STANCE** | What share of the tweets take a side at all? | control |

Two ways of answering:
- **Debate:** a bull agent and a bear agent each write the strongest case from the tweets; a judge reads the tweets plus both cases and answers.
- **No debate:** the same model answers directly from the tweets.

The prediction test asks: once we know today's volatility, its 5- and 22-day averages, the VIX (market fear index), tweet volume, earnings days and the day's sentiment (LEAN), does adding SPLIT help predict **tomorrow's** volatility?

Every test below was written down in advance (hypotheses, sample, analysis), run once on real data, and checked first on shuffled data to make sure the code itself cannot produce a fake signal.

---

## 3. Results since the midterm

### 3.1 Main test on the original dataset (E11, E13)
- **E11** (counts of bullish vs bearish tweets per day, ~49,900 tweets): a small in-sample link for the single-call and persona versions; debate did not pass (p 0.071 after correction). **No out-of-sample gain**, and the link mostly disappears once we control for how bullish the day was.
- **E13** (the stock-day SPLIT above, 1,249 stock-days): debate p 0.28, debate vs no-debate p 0.28, no out-of-sample gain.

### 3.2 Confirmation on a new, independent dataset (E15)
- 2015–2019, AAPL / AMZN / GOOGL / MSFT / TSLA, **6,285 stock-days** (~31 hours of model time on the 4070 Ti).
- Main test: p 0.127 (one sample of tweets) and 0.729 (average of three samples) after correction. Debate vs no-debate: p 0.243 / 0.604. No out-of-sample gain.
- **Where the apparent signal comes from:** without the sentiment controls, SPLIT looks strongly predictive (t 4.18); with them, it disappears. "Disagreement" days are mostly days with unusual sentiment, and sentiment already carries that information.

### 3.3 Is debate a better measuring tool? (E14, E16, cost)
- **Stability.** We measured each day twice from two different random samples of 30 tweets. On the original dataset debate was more stable (0.83 vs 0.66 with three samples), but on the larger new dataset **no-debate was more stable** (0.70 vs 0.53).
- **Cost.** One debate reading uses 3 model calls and **3.3× the tokens** of a direct answer.
- **Ablation (E16).** Giving the judge only the bull case, or only the bear case, works about as well as giving both. The back-and-forth structure itself adds nothing measurable.
- **Model size.** The 7B model cannot do the SPLIT judgment reliably; everything above uses Qwen2.5-14B.

### 3.4 Where debate and no-debate disagree most (error analysis)
The 20 days where the two methods differ most are all **strongly bearish days** (17 of them TSLA, mostly 2018–19). Debate calls them near-consensus ("almost everyone is bearish"); no-debate calls them highly divided ("bulls and bears are fighting"). Which reading is right depends on what humans mean by "divided" — **this is exactly what the human ratings (H2c) will decide.**

### 3.5 Upper bound
Our measurements are noisy (30 tweets out of a few hundred per day), and noise shrinks any real effect. So we asked: if the measurement had **no sampling noise at all**, how much could it add? Answer: at most **0.9% of the variance** of next-day volatility (one-sided 95% bound), which is less than what the VIX alone adds (1.2%), and about the same bound we get when the outcome is randomly shuffled, i.e. when there is nothing to find. Conclusion: reading more tweets per day would not change the result, so we are not running that experiment.

---

## 4. What this means for the project

1. **Economic conclusion (RQ2) — settled.** LLM-measured disagreement does not predict next-day volatility once sentiment and past volatility are known. This held on two datasets, four pre-registered tests and every robustness check. A careful, well-powered null result is a legitimate finding, and it is the main story of the final report.
2. **Method conclusion (RQ1) — half done.** Debate is more expensive and not more stable. Whether it measures disagreement **more like a human would** is still open. The human labels are the only evidence that can answer it.
3. **Lesson for the write-up.** Measurement reliability has to be checked at the level the regression actually uses; pooled numbers looked much better than the real ones, and that made our early power estimates too optimistic. This belongs in the final report's discussion.

---

## 5. What is left

| When | What | Who |
|---|---|---|
| **Now – Nov 7** | **Human labels**: E12 (100 tweets, ~25 min) and H2c (40 stock-days, ~3 h). Details in a separate message | everyone (E12), 3 volunteers (H2c) |
| ~Nov 7–10 | Score the labels; RQ1 results | Haosen |
| When announced | Sign up for a final presentation slot (first come, first served last time) | Haosen |
| Before our slot | Final presentation: 5 slides, 6 min + 2 min Q&A, 2–3 presenters | TBD |
| After midterm grades | Read the midterm feedback; it must be answered in the final report | all |
| Nov – Dec 15 | Final report: 8 pages + appendix (max 15). Section assignments to follow | all |

Still to decide: whether Mario's context ablation (direction 1, discussed Oct 14) stays in scope. It is not in the midterm milestones and has not been run.

---

## 6. Where to find things

- Experiment records (each with its pre-registration and results): `project/topic/` — E13 `2026-10-20-e13-prespec.md`, E14 `2026-10-21-e14-prespec.md`, E15 `2026-10-21-e15-prespec.md`, E16 `2026-10-23-e16-prespec.md`, measurement `2026-10-23-measurement-cost-and-errors.md`, upper bound `2026-10-28-upper-bound-prespec.md`
- Raw outputs: `project/code/analysis/results/`
- Midterm report source: `project/report/midterm/` (also on Overleaf)
