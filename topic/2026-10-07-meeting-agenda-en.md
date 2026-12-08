# Group Meeting Talking Points (Wed 2026-10-07, 5:30 PM PT)

> **Next deadline: midterm presentation, Oct 20 or Oct 22** (5% of the course grade). ⚠️ The format is what the professor said in class on Oct 1: **1 slide per group, one person, about 1 minute**, all merged into one class deck, possibly with ~30 seconds of Q&A. The website's "2 slides, 2 minutes" is outdated; the official announcement is still pending.
> We are not rewriting the proposal. All the changes go into the midterm presentation.
> Background notes (in Chinese): [`2026-10-01-ta-feedback-related-work.md`](2026-10-01-ta-feedback-related-work.md) and
> [`2026-10-07-literature-and-redesign.md`](2026-10-07-literature-and-redesign.md). Look there for exact numbers and sources.

---

## 1. Responding to the TA's feedback

The proposal scored 11/20. Almost every lost point was in Related Work (0.5/3) and Novelty (1/5).
The professor said the proposal is only 5% of the grade. **We don't need to go back and fix it. We should use the feedback for the midterm.**

| What the TA said | How the midterm presentation addresses it |
|---|---|
| **No cited works at all** | Our slide states how far existing work has gone and how we differ, backed by specific papers |
| **Three suggested papers** | All three appear in the comparison on our slide (see Section 2) |
| ⭐ **The premise is unjustified.** If the sentiment signal is weak, a better classifier won't show up in stock prediction | We stop assuming that better sentiment means better stock prediction. We evaluate sentiment accuracy on its own first, and treat stock prediction as a question to test |
| **Re-examine the unique contribution; feel free to work with the TAs** | The contribution becomes "take the debate apart and test what it actually contributes." We meet the TA once before the presentation to check the direction |

---

## 2. What the papers say, and why our original plan falls short

| Paper | What it did | Impact on our original plan |
|---|---|---|
| **TradingAgents** (2024) | Analyst agents, a bull/bear debate, a trader, and a risk team. Backtested on 5 stocks over 3 months | **Bull/bear debate has already been done**, so it isn't novel on its own. But they ran **no ablation** (removing one part at a time to see what each part contributes). Nobody knows whether the debate itself helps |
| **Vuong & Gauch** (2025) | Tweet emotion features plus an LSTM (Long Short-Term Memory network) to predict next-day big rise, stable, or big drop | **It uses our dataset, equinxx.** Our original plan is too close to it |
| **Chang & Chung** (2026) | Two LLMs (Large Language Models) debate to forecast market indicators; this beats a single LLM | "Is debate better than a single LLM?" has already been asked. But there is **no control with the same number of model calls**, so the gain may just come from more calls |
| **CEPR column** (the TA's link) | Tweet sentiment predicts intraday index moves at about 55% accuracy | The signal exists but is **weak**. And that result is for the index, intraday, with millions of tweets. We work with single stocks and next-day moves, where the signal will only be weaker |

**Other literature that undercuts the original plan:**
- **Debate ≈ voting.** *Debate or Vote* (NeurIPS 2025) and four other studies find that when the number of calls is held equal, debate's gain comes mostly from "asking several times and taking a vote."
- **The signal is weak.**
  - On a newer US stock dataset, the best model reaches only about 53%.
  - Zero-shot LLMs reach 50–52%.
  - Another paper on the same equinxx data found that sentiment features made no difference.
- **LLMs remember the answers.** GPT-4o predicts market direction with 80.6% accuracy before its training cutoff and 45.7% after.
- **LLMs aren't much better than small models.** On stock tweets, few-shot GPT-4 scores 72%. That ties a fine-tuned RoBERTa.

**Conclusion:** our original plan assumed three things:
1. LLMs are more accurate.
2. Debate is better.
3. Better sentiment means better stock prediction.

**The literature directly challenges all three.**

---

## 3. Proposed next step: revising the goal

**New goal:** stop trying to prove "our debate system is better." Instead, test **what the debate actually contributes, and whether that gain carries over to stock prediction**.

- **Keep:**
  - the equinxx data
  - the bull + bear + judge debate
  - the comparison with traditional ML (Machine Learning)
  - stock prediction
- **Add:**
  - Controls that use the same number of calls: 3 samples with a majority vote, and a single prompt that weighs both sides.
  - A baseline model fine-tuned on tweets.
  - A small test set we annotate ourselves from equinxx.
- **Project type:** application-focused → research-focused. We need to state this correctly in the presentation.

### What the midterm presentation needs (1 slide, ~1 minute, so both parts get compressed)

| | Content |
|---|---|
| **First half** | The problem, our method, and how we differ from prior work. Prior work uses debate as one block and never takes it apart. The literature shows that debate often fails to beat voting at the same number of calls. We take it apart for tweet sentiment labeling |
| **Second half** | Preliminary results and what remains before the final report. The minimum: **a first comparison of single call / 3-sample vote / bull–bear debate on a small batch of tweets we labeled ourselves**, plus inter-annotator agreement κ (Cohen's kappa) |

**Decisions needed today:**
1. Do we agree on this goal?
2. Is equinxx the main dataset? The 862k-tweet dataset would become an optional comparison.
3. How many tweets go in our test set, and what are the annotation rules?

---

## 4. Tasks before the midterm presentation

**Direction**
- Confirm the new goal and write a one-sentence problem statement
- Meet the TA to check the direction

**Data and annotation**
- Profile equinxx (tweets per stock, date distribution) and decide how to sample
- Write the annotation rules. Two people label the same batch and we compute κ. If κ is too low, revise the rules
- Label a first batch of test tweets, enough for the preliminary comparison

**Experiments**
- Get the LLM pipeline running on a small sample: single call / 3-sample vote / bull–bear debate
- Record actual token usage and estimate the cost of a full run
- Traditional baseline (TF-IDF, i.e. Term Frequency–Inverse Document Frequency, + logistic regression): **wait until HW1 is due on Oct 13**. HW1 is individual work, so don't share code before the deadline
- Zero-shot FinBERT baseline: can run now

**Presentation**
- Put together the prior-work comparison for the slide, and open and check every cited paper
- Make the 1 slide; watch for the submission deadline in the announcement
- Pick the presenter, rehearse to 1 minute, and prepare for Q&A
- Confirm whether we present on Oct 20 or Oct 22

**Timeline:** Oct 13 HW1 due → slides final around Oct 18 → presentation on Oct 20 or 22.

> 📝 Corrected after the meeting (2026-10-07): the presentation is 1 slide / 1 minute.
