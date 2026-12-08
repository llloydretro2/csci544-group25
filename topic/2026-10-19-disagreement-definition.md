# How we turn tweets into a "disagreement" number

*Group 25 · written 2026-10-19 for Mario's question on Slack. Code that does all of this already exists:
`project/code/carc/pilot_v2.py` (per-tweet scores) and `project/code/analysis/` (daily aggregation and regression).*

## In one paragraph

Every method we compare ends in the **same kind of number for each tweet: c, the probability that the author is
bullish on the stock** (0 = clearly bearish, 1 = clearly bullish). We turn c into a per-tweet disagreement score
**d = 1 − |2c − 1|**, which is 1 when the call is 50/50 and 0 when it is one-sided. We drop tweets that take no stance,
average d over a stock's tweets for the day to get **D(stock, day)**, and ask (RQ1) which method's D tracks human
disagreement best and (RQ2) whether D predicts next-day volatility beyond past volatility and VIX.

---

## 1. The components (corrected diagram)

The four methods are **parallel arms**, each scoring the same tweet. They are not stages feeding into one another:
the personas and the sampling arm do **not** feed the debate, and the bull and bear agents are **not** labellers —
they write arguments, and only the judge gives a score.

```
                     ┌─ Single call ──────────── 1 call:  "P(bullish), 0–100"            → c
                     │
                     ├─ Independent sampling ─── 3 calls: same question, temperature 1   → c₁ c₂ c₃
 tweet ─ stance? ────┤
 (yes / no)          ├─ Independent personas ─── 3 calls: same question, 3 investor       → c₁ c₂ c₃
                     │                                    system prompts
                     │
                     └─ Debate ── Bull agent: strongest bullish case (text) ─┐
                                  Bear agent: strongest bearish case (text) ─┴→ Judge reads both → c
                                                                               (asked twice, arguments in
                                                                                both orders, averaged)
 FinBERT (traditional baseline, no LLM): P(pos), P(neg), P(neu)  →  c = P(pos) / (P(pos) + P(neg))
```

Same model and the same number of calls (3) for sampling, personas and debate (bull + bear + judge), so a difference
can't come from "computing more". The judge's second read in swapped order is an extra call that removes a position bias
we measured (the judge leans toward whichever argument it sees first, by about 0.07 in c).

## 2. Per tweet: from c to d

```
d = 1 − |2c − 1|
```

| c (P bullish) | 0.95 | 0.75 | 0.55 | 0.50 | 0.30 | 0.10 |
|---|---|---|---|---|---|---|
| **d** | 0.10 | 0.50 | 0.90 | **1.00** | 0.60 | 0.20 |

For the arms that produce three answers there are two options, and we report both:

- **d of the mean**: average the three c's, then apply the formula;
- **spread**: the standard deviation of the three c's — the way prior work (*The Market's Mirror*, Wang & Zhang)
  measures disagreement among independently answering agents.

## 3. The stance filter — why we don't use bull / bear / neutral probabilities

A tweet with **no stance** ("$AAPL $TSLA $SPY — good luck this week!") also gets c ≈ 0.5, so d ≈ 1: it would count as
*maximally contested* when it is really *empty*. The bull / bear / neutral formulation ChatGPT suggested (e.g. entropy
over the three probabilities) has the same problem: a neutral tweet scores high.

This is not hypothetical. FinBERT labels **76%** of our tweets neutral, and our 7B model says only about **19%** take a
stance. So each tweet first gets one extra call — *"Is the author saying, or clearly implying, that the stock will go up
or down? yes / no"* — and **only tweets with a stance enter D**. The share of stance tweets is kept as its own variable.

## 4. Per stock-day: D

For stock *s* on trading day *t*, take up to 20 tweets posted before the close (≥ 10 kept tweets that day; 856
stock-days qualify), keep the stance tweets, and average:

```
D(s, t) = mean of d over the stance tweets
```

**A design choice to settle as a group.** D above measures how *contested each tweet is* (within-tweet). The finance
literature (Antweiler & Frank 2004) measures how much *different posters disagree with each other* (across tweets):
with B = (n_bull − n_bear) / (n_bull + n_bear) over the day's labelled messages,

```
D_AF = sqrt(1 − B²)        (0 = everyone on one side, 1 = evenly split)
```

Both come from the same per-tweet outputs at no extra cost — the across-tweet version just uses each tweet's side
(c > 0.5) or the spread of c across tweets. **Proposal: compute both and report both**; the debate's distinctive claim
is about the within-tweet version.

## 5. Worked example (made-up numbers, one stock-day)

AAPL, one day, four tweets:

| Tweet | Stance? | Single call c → d | Debate (judge) c → d |
|---|---|---|---|
| T1 "AAPL to the moon 🚀" | yes | 0.95 → 0.10 | 0.95 → 0.10 |
| T2 "Earnings great, but this valuation is insane" | yes | 0.85 → **0.30** | 0.55 → **0.90** |
| T3 "AAPL news: [link]" | **no** | (dropped) | (dropped) |
| T4 "Selling my AAPL, way overpriced" | yes | 0.15 → 0.30 | 0.10 → 0.20 |
| **D for the day** | | (0.10 + 0.30 + 0.30) / 3 = **0.23** | (0.10 + 0.90 + 0.20) / 3 = **0.40** |

- The single call reads T2 as bullish ("earnings great"); the debate surfaces the bear side ("valuation insane"),
  so the judge lands near 50/50. That is the case the debate is built for.
- Personas on T2 might give 0.85, 0.85, 0.80: d of the mean = 1 − |2 × 0.833 − 1| = 0.33, spread = 0.02 — three
  personas of one model tend to agree, which is what we saw in the pilot.
- Across tweets (Antweiler & Frank): T1 and T2 lean bullish, T4 bearish → B = (2 − 1) / 3 = 0.33,
  D_AF = sqrt(1 − 0.33²) = **0.94**.

## 6. How D is evaluated

| | Ground truth (Y) | Prediction (Ŷ) | Metric |
|---|---|---|---|
| **RQ1** — does the debate measure disagreement better? | Per tweet: how much **human annotators** disagree — same formula, with c = share of annotators saying bullish | Each arm's d | Spearman correlation; the debate should be highest |
| **RQ2** — does it predict volatility? | Next-day log volatility (from the day's high / low prices) | Regression: past volatility + VIX + tweet count + ticker effects, **+ D** | R² and error on the last 30% of trading days (held out) |

## 7. Where we are (honest version)

- The debate's per-tweet scores are spread out and **stable** (rank correlation 0.81 when the two arguments swap
  order), and differ from a single call (it reverses the single call's side on ~26% of tweets).
- The baseline is strong: held-out R² **0.44** from past volatility + VIX (0.50 with weekly / monthly volatility),
  and a **FinBERT** disagreement score adds nothing on top.
- **Not shown yet:** that the debate's D predicts volatility, or that it tracks human disagreement. Those need the full
  run (queued on CARC) and a small round of human labels.
- The pilot numbers come from a 4-bit 7B model run on a laptop while the cluster job waits.
