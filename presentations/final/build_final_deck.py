"""Build the Group 25 final-presentation deck (draft v1).

Run:  python3 project/presentations/final/build_final_deck.py
Out:  project/presentations/2026-11-19-final-group25.pptx

Every number comes from project/topic/2026-11-10-results-summary-for-team.md
(section given in each slide's speaker notes). Speaker notes hold the time and
word budget and the points to cover; the spoken script is the team's to write.
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = Path(__file__).resolve().parents[1] / "2026-11-19-final-group25.pptx"

# ---------- palette & fonts ----------
NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x6B, 0x72, 0x80)
TINT = RGBColor(0xF1, 0xF4, 0xF8)
LINE = RGBColor(0xC9, 0xD1, 0xDC)
BULL = RGBColor(0x2E, 0x7D, 0x32)
BULL_T = RGBColor(0xE6, 0xF2, 0xE7)
BEAR = RGBColor(0xC6, 0x28, 0x28)
BEAR_T = RGBColor(0xFB, 0xE9, 0xE9)
AMBER = RGBColor(0xD9, 0x8A, 0x1C)
AMBER_T = RGBColor(0xFD, 0xF1, 0xDF)
GREY_BAR = RGBColor(0xA9, 0xB4, 0xC2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD = "Cambria"
BODY = "Calibri"

W, H = 13.333, 7.5
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]


# ---------- helpers ----------
def _run(p, text, size, color, bold=False, italic=False, font=BODY):
    r = p.add_run()
    r.text = text
    f = r.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
    f.color.rgb = color
    return r


def text(slide, x, y, w, h, paras, size=16, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, font=BODY, space_after=4, name=None):
    """paras: list of paragraphs; each paragraph is a str or a list of
    (text, {size, color, bold, italic, font}) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            _run(p, t, o.get("size", size), o.get("color", color),
                 o.get("bold", False), o.get("italic", False), o.get("font", font))
    return tb


def box(slide, x, y, w, h, fill=TINT, line=None, radius=0.08, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def badge(slide, x, y, d, label, fill, color=WHITE, size=16):
    c = box(slide, x, y, d, d, fill=fill, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, label, size, color, bold=True)
    return c


def arrow(slide, x1, y1, x2, y2, color=MUTED, width=2.0, dash=False):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    if dash:
        ln.append(etree.SubElement(ln, qn("a:prstDash"), val="dash"))
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


def hline(slide, x1, x2, y, color, width=1.5, dash=True):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y), Inches(x2), Inches(y))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        ln = c.line._get_or_add_ln()
        etree.SubElement(ln, qn("a:prstDash"), val="dash")
    return c


page_no = [0]


def content_slide(title, notes):
    s = prs.slides.add_slide(BLANK)
    page_no[0] += 1
    text(s, 0.6, 0.38, 12.1, 0.85, [[(title, {"font": HEAD, "bold": True, "size": 30, "color": NAVY})]],
         anchor=MSO_ANCHOR.MIDDLE, name="Title")
    text(s, 0.6, 7.02, 6, 0.3, "Group 25 · CSCI 544 final presentation", size=10, color=MUTED)
    text(s, 11.7, 7.02, 1.0, 0.3, str(page_no[0]), size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def style_chart(chart, size=13):
    chart.has_title = False
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.font.color.rgb = INK


def manual_plot_layout(chart, x, y, w, h):
    """Pin the inner plot area (fractions of the chart frame) so overlays line up."""
    plot_area = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    old = plot_area.find(qn("c:layout"))
    if old is not None:
        plot_area.remove(old)
    layout = etree.SubElement(plot_area, qn("c:layout"))
    plot_area.remove(layout)
    plot_area.insert(0, layout)
    ml = etree.SubElement(layout, qn("c:manualLayout"))
    for tag, val in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"),
                     ("x", x), ("y", y), ("w", w), ("h", h)):
        etree.SubElement(ml, qn(f"c:{tag}"), val=str(val))


def no_gridlines(axis):
    axis.has_major_gridlines = False
    axis.format.line.color.rgb = LINE


# =====================================================================
# 0. Team divider (not presented)
# =====================================================================
s = prs.slides.add_slide(BLANK)
bg = s.background.fill
bg.solid()
bg.fore_color.rgb = NAVY
text(s, 0.9, 1.5, 11.5, 0.6, [[("TEAM 25", {"bold": True, "size": 20, "color": AMBER})]])
text(s, 0.9, 2.2, 11.5, 2.0,
     [[("Debating Sentiment, Forecasting Stocks: An Agentic LLM Pipeline for Price and Volatility Prediction",
        {"font": HEAD, "bold": True, "size": 36, "color": WHITE})]], name="Title")
text(s, 0.9, 4.65, 11.5, 0.5,
     "Mike Arguelles · Haosen Cao · Kevin Kuo · Will Liao · Nikita Shenoy · Mario Vigil",
     size=18, color=RGBColor(0xCB, 0xD5, 0xE1))
text(s, 0.9, 5.2, 11.5, 0.4, "CSCI 544 · Final presentation · Nov 19, 2026", size=14,
     color=RGBColor(0x94, 0xA3, 0xB8))
s.notes_slide.notes_text_frame.text = (
    "Divider slide — not presented, takes no time.\n"
    "TO DECIDE: the registered title still says 'Price and Volatility'; price prediction was dropped after the "
    "Oct 1 feedback. Keep it (it matches the sign-up sheet) or retitle.")

# =====================================================================
# 1. Problem
# =====================================================================
s = content_slide(
    "Does crowd disagreement on Twitter predict tomorrow's volatility?",
    "⏱ 20 s · ≤ 45 words\n"
    "Points: input = one stock's tweets on one day; output = a disagreement score; target = next-day volatility. "
    "Finance motivation: disagreement goes with volatility and volume (Antweiler & Frank 2004), while tweet sentiment "
    "barely predicts direction. Say the answer up front: no, not beyond sentiment.\n"
    "Source: results summary §3, §4.3.")
cards = [
    ("INPUT", "Tweets about stock s on day t", "posted before the 4 PM close", TINT, NAVY, INK),
    ("MEASURE", "D(s, t): how divided are the authors?", "read by a bull–bear LLM debate", NAVY, AMBER, WHITE),
    ("TARGET", "Volatility on day t + 1", "log Parkinson σ from the day's high and low", TINT, NAVY, INK),
]
cx, cw, gap = 0.6, 3.7, 0.5
for i, (head, main, sub, fill, hc, mc) in enumerate(cards):
    x = cx + i * (cw + gap)
    box(s, x, 1.55, cw, 1.95, fill=fill)
    text(s, x + 0.3, 1.75, cw - 0.6, 0.35, [[(head, {"bold": True, "size": 13, "color": hc})]])
    text(s, x + 0.3, 2.15, cw - 0.6, 0.8, [[(main, {"bold": True, "size": 20, "color": mc})]])
    text(s, x + 0.3, 2.95, cw - 0.6, 0.4, sub, size=13, color=MUTED if fill == TINT else RGBColor(0xCB, 0xD5, 0xE1))
    if i < 2:
        arrow(s, x + cw + 0.06, 2.52, x + cw + gap - 0.06, 2.52, color=NAVY, width=2.5)
box(s, 0.6, 3.85, 12.1, 1.45, fill=WHITE, line=LINE)
text(s, 0.9, 4.0, 11.5, 0.5,
     [[("log σ(t+1)  =  ", {"font": HEAD, "size": 21, "color": NAVY}),
       ("past volatility + VIX + tweet count + sentiment", {"font": HEAD, "size": 21, "color": MUTED}),
       ("  +  γ · D(t)", {"font": HEAD, "size": 21, "color": NAVY, "bold": True})]])
text(s, 0.9, 4.6, 11.5, 0.5, [[("Question: ", {"bold": True}), ("is γ > 0 once markets and sentiment are known?", {})]],
     size=16, color=INK)
box(s, 0.6, 5.6, 7.6, 1.1, fill=TINT)
text(s, 0.9, 5.72, 7.1, 0.9,
     [[("Why disagreement: ", {"bold": True}),
       ("investor disagreement goes with volatility and volume (Antweiler & Frank, 2004); tweet sentiment barely "
        "predicts price direction.", {})]], size=14, anchor=MSO_ANCHOR.MIDDLE)
box(s, 8.5, 5.6, 4.2, 1.1, fill=AMBER_T)
text(s, 8.8, 5.72, 3.7, 0.9,
     [[("Our answer: ", {"bold": True, "color": AMBER}), ("no — not beyond sentiment", {"bold": True})]],
     size=17, anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# 2. Method + prior work
# =====================================================================
s = content_slide(
    "A bull–bear debate reads each stock-day's tweets",
    "⏱ 35 s · ≤ 75 words\n"
    "Points: up to 30 tweets per stock-day; bull and bear agents each write the strongest case (≤120 words, told to "
    "concede if the tweets don't support them); the judge reads tweets + both cases, in both orders, and gives SPLIT "
    "and LEAN as separate numbers so sentiment can be controlled. Baseline: same questions without debate. "
    "Novelty: prior work samples agents independently and predicts volume/returns; ours debate, matched budget, "
    "volatility, human check.\n"
    "Source: results summary §8 (E13 design), midterm slide 1.")
# tweets
box(s, 0.6, 2.05, 2.5, 1.75, fill=TINT)
text(s, 0.8, 2.2, 2.1, 1.5,
     [[("≤ 30 tweets", {"bold": True, "size": 22, "color": NAVY})],
      [("one stock, one day; random sample in posting order", {"size": 13, "color": MUTED})]])
# bull / bear
box(s, 3.75, 1.45, 3.0, 1.2, fill=BULL_T)
text(s, 3.95, 1.55, 2.6, 1.0,
     [[("Bull agent", {"bold": True, "size": 18, "color": BULL})],
      [("strongest bullish case, ≤ 120 words", {"size": 13})]])
box(s, 3.75, 3.2, 3.0, 1.2, fill=BEAR_T)
text(s, 3.95, 3.3, 2.6, 1.0,
     [[("Bear agent", {"bold": True, "size": 18, "color": BEAR})],
      [("strongest bearish case, ≤ 120 words", {"size": 13})]])
# judge
box(s, 7.4, 2.05, 2.5, 1.75, fill=NAVY)
text(s, 7.6, 2.2, 2.1, 1.5,
     [[("Judge", {"bold": True, "size": 20, "color": WHITE})],
      [("reads the tweets + both cases, in both orders", {"size": 13, "color": RGBColor(0xCB, 0xD5, 0xE1)})]])
# outputs
box(s, 10.5, 1.6, 2.2, 1.15, fill=AMBER_T)
text(s, 10.7, 1.7, 1.8, 1.0,
     [[("SPLIT 0–100", {"bold": True, "size": 17, "color": AMBER})], [("how divided?", {"size": 13})]])
box(s, 10.5, 3.1, 2.2, 1.15, fill=TINT)
text(s, 10.7, 3.2, 1.8, 1.0,
     [[("LEAN 0–100", {"bold": True, "size": 17, "color": NAVY})], [("bullish vs bearish", {"size": 13})]])
arrow(s, 3.1, 2.5, 3.72, 2.05)
arrow(s, 3.1, 3.35, 3.72, 3.8)
arrow(s, 6.78, 2.05, 7.37, 2.5)
arrow(s, 6.78, 3.8, 7.37, 3.35)
arrow(s, 3.1, 2.92, 7.37, 2.92, dash=True)
arrow(s, 9.93, 2.6, 10.47, 2.2)
arrow(s, 9.93, 3.25, 10.47, 3.65)
text(s, 0.6, 4.6, 12.1, 0.35,
     [[("Baseline — no debate: ", {"bold": True, "color": INK}),
       ("the same two questions answered straight from the tweets  ·  6 calls per day (debate) vs 4 (no debate)", {})]],
     size=13, color=MUTED)
box(s, 0.6, 5.15, 5.9, 1.6, fill=TINT)
text(s, 0.85, 5.28, 5.4, 1.4,
     [[("Prior work", {"bold": True, "size": 15, "color": NAVY})],
      [("LLM personas or stance agents answer ", {}), ("independently", {"bold": True}),
       ("; their spread predicts volume or returns.", {})],
      [("Market's Mirror '25 · Wang & Zhang '26 · Cheng et al. '26", {"size": 12, "color": MUTED})]], size=14)
box(s, 6.8, 5.15, 5.9, 1.6, fill=AMBER_T)
text(s, 7.05, 5.28, 5.4, 1.4,
     [[("What's new here", {"bold": True, "size": 15, "color": AMBER})],
      [("Agents ", {}), ("debate", {"bold": True}), (", compared with independent answers at the same budget; target is ", {}),
       ("volatility", {"bold": True}), ("; checked against human raters.", {})]], size=14)

# =====================================================================
# 3. Since the midterm
# =====================================================================
s = content_slide(
    "Since the midterm: we fixed what we measure",
    "⏱ 25 s · ≤ 55 words\n"
    "Points: rubric gives 2 points for progress *relative to the midterm plan* and wants direction changes justified. "
    "Left = the change and why (first full test voided: averaging per-tweet ambiguity measures unclear tweets, not "
    "investors who disagree; no measure beat the baseline). Right = the 4 steps we promised at the midterm.\n"
    "TO DECIDE: step 4 (Mario's context ablation) — done, dropped, or 'replaced by E16'.\n"
    "Source: results summary §6, §8, §10; midterm slide 2.")
steps = [
    ("MIDTERM", "Average how ambiguous each tweet is:  d = 1 − |2c − 1|", "c = judge's probability the tweet is bullish", TINT, NAVY, INK),
    ("PROBLEM", "An ambiguous tweet ≠ investors who disagree", "first full test voided; nothing beat the baseline (test R² 0.495)", BEAR_T, BEAR, INK),
    ("NOW", "Debate reads the whole stock-day → SPLIT, with sentiment controlled", "+ a new, independent 2015–19 dataset", NAVY, AMBER, WHITE),
]
y = 1.5
for i, (head, main, sub, fill, hc, mc) in enumerate(steps):
    box(s, 0.6, y, 5.9, 1.45, fill=fill)
    text(s, 0.85, y + 0.12, 5.4, 0.3, [[(head, {"bold": True, "size": 12, "color": hc})]])
    text(s, 0.85, y + 0.42, 5.4, 0.6, [[(main, {"bold": True, "size": 16, "color": mc})]])
    text(s, 0.85, y + 1.0, 5.4, 0.35, sub, size=12,
         color=MUTED if fill != NAVY else RGBColor(0xCB, 0xD5, 0xE1))
    if i < 2:
        arrow(s, 3.55, y + 1.47, 3.55, y + 1.73, color=NAVY, width=2.0)
    y += 1.75
text(s, 7.0, 1.5, 5.7, 0.4, [[("Midterm plan  →  status", {"bold": True, "size": 17, "color": NAVY})]])
plan = [
    ("✓", BULL, "Full debate run", "49,923 tweets; 1,249 + 6,285 stock-days"),
    ("✓", BULL, "Main test vs single call, personas, FinBERT", "three experiments: E11, E13, E15"),
    ("✓", BULL, "Human labels: validity + upper bound", "100 tweets × 5 raters · 40 days × 3 raters"),
    ("?", AMBER, "Ablation: more context for the model", "TBD — or replaced by the component ablation (E16)"),
]
y = 2.05
for mark, col, main, sub in plan:
    badge(s, 7.0, y + 0.05, 0.5, mark, col, size=18)
    text(s, 7.7, y, 5.0, 0.35, [[(main, {"bold": True, "size": 15})]])
    text(s, 7.7, y + 0.36, 5.0, 0.35, sub, size=13, color=MUTED)
    y += 0.95
box(s, 7.0, 5.95, 5.7, 0.8, fill=TINT)
text(s, 7.2, 6.02, 5.3, 0.66,
     [[("Added: ", {"bold": True}), ("a more stable v2 measure (E14), a new dataset (E15), "
                                     "which part of the debate matters (E16)", {})]],
     size=13, anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# 4. Setup
# =====================================================================
s = content_slide(
    "Setup: two datasets, frozen prompts, strong baselines",
    "⏱ 25 s · ≤ 55 words\n"
    "Points: two datasets (the second designed blind: prompts frozen, data not looked at); one local open model; "
    "baselines from markets, sentiment, classic NLP and simpler LLM methods; separate metrics for RQ1 (measurement) "
    "and RQ2 (prediction). Context: past volatility + VIX already explain about half of tomorrow's volatility.\n"
    "Source: results summary §3, §4, §5.1, §10.")
quad = [
    ("D", NAVY, "Data", [
        [("equinxx tweets, 2021–22: ", {"bold": True}), ("6 stocks, 1,249 stock-days", {})],
        [("Top Companies tweets, 2015–19: ", {"bold": True}), ("5 stocks, 6,285 stock-days — prompts frozen, data unseen", {})]]),
    ("M", AMBER, "Model", [
        [("Qwen2.5-14B-Instruct, 4-bit, on one local GPU", {})],
        [("temperature 0 · ~177k calls on the new data · no paid API", {"color": MUTED})]]),
    ("B", BULL, "Baselines", [
        [("Market: ", {"bold": True}), ("past volatility (1/5/22 days), VIX, tweet count", {})],
        [("Sentiment: ", {"bold": True}), ("LEAN  ·  ", {}), ("NLP: ", {"bold": True}), ("FinBERT", {})],
        [("LLM: ", {"bold": True}), ("single call, no debate, 3 personas", {})]]),
    ("E", BEAR, "Metrics", [
        [("RQ1 measurement: ", {"bold": True}), ("agreement with humans, retest reliability, cost", {})],
        [("RQ2 prediction: ", {"bold": True}), ("t-test (Holm-corrected), out-of-sample R², upper bound", {})]]),
]
for i, (lab, col, head, body) in enumerate(quad):
    x = 0.6 + (i % 2) * 6.2
    y = 1.5 + (i // 2) * 2.35
    box(s, x, y, 5.9, 2.1, fill=TINT)
    badge(s, x + 0.25, y + 0.25, 0.55, lab, col, size=18)
    text(s, x + 1.0, y + 0.3, 4.6, 0.45, [[(head, {"bold": True, "size": 18, "color": NAVY})]])
    text(s, x + 1.0, y + 0.82, 4.65, 1.25, body, size=14, space_after=5)
box(s, 0.6, 6.25, 12.1, 0.55, fill=AMBER_T)
text(s, 0.85, 6.3, 11.6, 0.45,
     [[("Bar to beat: ", {"bold": True, "color": AMBER}),
       ("past volatility + VIX alone explain about half of tomorrow's volatility (held-out R² 0.50)", {})]],
     size=14, anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# 5. Humans (RQ1)
# =====================================================================
s = content_slide(
    "Humans cannot tell debate and a single call apart",
    "⏱ 30 s · ≤ 65 words\n"
    "Points: E12 — 100 tweets, 5 annotators: overall direction accuracy single 95% / debate 94%, inside the "
    "annotators' 91–96%. On the 15 tweets where the two methods disagree, single call is right on 11 vs 4, but "
    "permutation p = 0.63 → no winner. H2c — 40 stock-days, 3 raters: raters agree poorly (ICC 0.35 < 0.50, our "
    "pre-set threshold), so by the rule fixed in advance no verdict.\n"
    "Source: results summary §14; prespec project/topic/2026-11-09-rq1-annotation-prespec.md.")
box(s, 0.6, 1.5, 6.6, 5.25, fill=TINT)
text(s, 0.85, 1.65, 6.1, 0.7,
     [[("Single tweets", {"bold": True, "size": 18, "color": NAVY})],
      [("100 tweets × 5 annotators · direction accuracy", {"size": 13, "color": MUTED})]])
stats = [("95%", "single call", NAVY), ("94%", "debate", NAVY), ("91–96%", "annotators", MUTED)]
for i, (v, lab, col) in enumerate(stats):
    x = 0.85 + i * 2.05
    text(s, x, 2.45, 2.0, 0.6, [[(v, {"bold": True, "size": 30, "color": col, "font": HEAD})]])
    text(s, x, 3.05, 2.0, 0.3, lab, size=13, color=MUTED)
text(s, 0.85, 3.55, 6.1, 0.35,
     [[("Where the two disagree (15 tweets): who matches the human majority?", {"bold": True, "size": 14})]])
cd = CategoryChartData()
cd.categories = ["Single call", "Debate"]
cd.add_series("Tweets right", (11, 4))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.75), Inches(3.9), Inches(4.4), Inches(1.75), cd)
ch = gf.chart
style_chart(ch)
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(14)
pl.data_labels.font.bold = True
ser = pl.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = NAVY
ch.value_axis.maximum_scale = 15
ch.value_axis.minimum_scale = 0
ch.value_axis.visible = False
no_gridlines(ch.value_axis)
ch.category_axis.reverse_order = True
ch.category_axis.format.line.color.rgb = LINE
ch.category_axis.tick_labels.font.size = Pt(13)
text(s, 5.2, 4.35, 1.85, 1.0,
     [[("of 15", {"size": 13, "color": MUTED})], [("p = 0.63", {"bold": True, "size": 18, "color": BEAR})],
      [("no winner", {"size": 13, "color": MUTED})]])
text(s, 0.85, 5.85, 6.1, 0.75,
     "Overall both methods are at human level; the contested set is too small to pick one.",
     size=13, color=MUTED)
# H2c
box(s, 7.5, 1.5, 5.2, 5.25, fill=TINT)
text(s, 7.75, 1.65, 4.7, 0.7,
     [[("Whole stock-days", {"bold": True, "size": 18, "color": NAVY})],
      [("40 days × 3 raters · \"how divided are the authors?\"", {"size": 13, "color": MUTED})]])
text(s, 7.75, 2.45, 4.7, 0.6, [[("ICC 0.35", {"bold": True, "size": 30, "color": BEAR, "font": HEAD})]])
text(s, 7.75, 3.05, 4.7, 0.3, "agreement among the three raters", size=13, color=MUTED)
# gauge 0..1
gx, gw, gy = 7.75, 4.6, 3.95
box(s, gx, gy, gw, 0.32, fill=WHITE, line=LINE, radius=0.5)
box(s, gx, gy, gw * 0.35, 0.32, fill=BEAR, radius=0.5)
tx = gx + gw * 0.50
c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(tx), Inches(gy - 0.2), Inches(tx), Inches(gy + 0.52))
c.line.color.rgb = NAVY
c.line.width = Pt(2.25)
text(s, gx, gy + 0.45, 1.0, 0.3, "0", size=12, color=MUTED)
text(s, gx + gw - 1.0, gy + 0.45, 1.0, 0.3, "1", size=12, color=MUTED, align=PP_ALIGN.RIGHT)
text(s, tx - 1.2, gy + 0.6, 2.4, 0.55, [[("0.50 needed", {"bold": True, "size": 13, "color": NAVY})],
                                        [("for a verdict (set in advance)", {"size": 12, "color": MUTED})]],
     align=PP_ALIGN.CENTER)
text(s, 7.75, 5.55, 4.7, 1.05,
     "People cannot rate day-level disagreement consistently, so the human average cannot referee the two methods.",
     size=13, color=MUTED)

# =====================================================================
# 6. Cost, stability, ablation, error analysis
# =====================================================================
s = content_slide(
    "Debate costs 3× more, and one side's argument is enough",
    "⏱ 35 s · ≤ 75 words\n"
    "Points: one debate reading = 4,621 tokens vs 1,382 for a direct question (3.3×). E16 ablation on 200 days, two "
    "tweet samples each: giving the judge only the bull or only the bear case is as stable as the full debate; every "
    "debate variant is less stable than no debate (0.52–0.58 vs 0.79). Error analysis: the 20 days where debate and "
    "no debate differ most are all strongly bearish — the bull agent concedes, so the judge calls it consensus.\n"
    "Source: results summary §11.1, §11.3, §12.")
box(s, 0.6, 1.5, 3.9, 2.1, fill=NAVY)
text(s, 0.85, 1.62, 3.4, 0.9, [[("3.3×", {"bold": True, "size": 44, "color": AMBER, "font": HEAD})]])
text(s, 0.85, 2.55, 3.4, 0.95,
     [[("tokens per reading", {"bold": True, "size": 15, "color": WHITE})],
      [("4,621 (debate) vs 1,382 (direct)", {"size": 13, "color": RGBColor(0xCB, 0xD5, 0xE1)})]])
box(s, 0.6, 3.85, 3.9, 2.9, fill=BEAR_T)
text(s, 0.85, 3.98, 3.45, 2.7,
     [[("Error analysis", {"bold": True, "size": 15, "color": BEAR})],
      [("The 20 days where the two differ most are ", {}), ("all strongly bearish", {"bold": True}),
       (" (17 TSLA): the bull agent concedes, the judge calls it consensus.", {})],
      [("e.g. TSLA 2018-04-17, SPLIT:", {"size": 13, "color": MUTED})]], size=14, space_after=6)
text(s, 0.85, 5.75, 1.6, 0.9, [[("5", {"bold": True, "size": 30, "color": NAVY, "font": HEAD})],
                               [("debate", {"size": 13, "color": MUTED})]], space_after=0)
text(s, 2.45, 5.75, 1.9, 0.9, [[("85", {"bold": True, "size": 30, "color": AMBER, "font": HEAD})],
                               [("no debate", {"size": 13, "color": MUTED})]], space_after=0)
cd = CategoryChartData()
cd.categories = ["Full debate", "Bull case only", "Bear case only", "Cases only, no tweets", "No debate"]
cd.add_series("Retest reliability", (0.52, 0.53, 0.55, 0.58, 0.79))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(4.8), Inches(1.95), Inches(7.9), Inches(4.8), cd)
ch = gf.chart
style_chart(ch, 13)
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 55
pl.has_data_labels = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.number_format = "0.00"
pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(14)
pl.data_labels.font.bold = True
ser = pl.series[0]
for i in range(5):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = AMBER if i == 4 else GREY_BAR if i in (1, 2, 3) else NAVY
ch.value_axis.minimum_scale = 0
ch.value_axis.maximum_scale = 1
ch.value_axis.visible = False
no_gridlines(ch.value_axis)
ch.category_axis.reverse_order = True
ch.category_axis.format.line.color.rgb = LINE
ch.category_axis.tick_labels.font.size = Pt(14)
text(s, 4.8, 1.5, 7.9, 0.45,
     [[("What the judge sees → retest reliability ", {"bold": True, "size": 15, "color": NAVY}),
       ("(200 days, two tweet samples each)", {"size": 13, "color": MUTED})]])

# =====================================================================
# 7. Main RQ2 result
# =====================================================================
s = content_slide(
    "The “signal” disappears once sentiment is controlled",
    "⏱ 35 s · ≤ 75 words\n"
    "Points: three experiments, same pattern — without the day's sentiment in the regression, disagreement looks "
    "significant; with it, it does not. E11 controls net bullishness B; E13 and E15 control LEAN (E15 also |LEAN|). "
    "E15 is the pre-registered confirmation on new data: t 1.86, Holm p 0.13, no out-of-sample gain, same without "
    "TSLA; debate adds nothing beyond no debate.\n"
    "Source: results summary §7, §8, §10.")
cd = CategoryChartData()
cd.categories = ["E11 · single tweets, 2021–22", "E13 · stock-day, 2021–22", "E15 · new data, 2015–19"]
cd.add_series("Without sentiment control", (2.10, 1.97, 4.18))
cd.add_series("With sentiment control", (0.70, 1.08, 1.86))
CH_X, CH_Y, CH_W, CH_H = 0.6, 1.45, 8.3, 5.35
PX, PY, PW, PH = 0.08, 0.04, 0.9, 0.78
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(CH_X), Inches(CH_Y), Inches(CH_W), Inches(CH_H), cd)
ch = gf.chart
style_chart(ch, 13)
manual_plot_layout(ch, PX, PY, PW, PH)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(13)
pl = ch.plots[0]
pl.gap_width = 70
pl.overlap = -5
pl.has_data_labels = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.number_format = "0.00"
pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(14)
pl.data_labels.font.bold = True
for ser, col in zip(pl.series, (GREY_BAR, NAVY)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
va = ch.value_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 5, 1
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE5, 0xE9, 0xEF)
va.format.line.fill.background()
va.tick_labels.font.size = Pt(12)
va.has_title = True
va.axis_title.text_frame.text = "t-statistic of disagreement"
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.category_axis.format.line.color.rgb = LINE
ch.category_axis.tick_labels.font.size = Pt(13)
y196 = CH_Y + CH_H * (PY + PH * (1 - 1.96 / 5))
hline(s, CH_X + CH_W * PX, CH_X + CH_W * (PX + PW), y196, BEAR, width=1.75)
hline(s, CH_X + CH_W * PX + 0.25, CH_X + CH_W * PX + 0.75, CH_Y + 0.3, BEAR, width=1.75)
text(s, CH_X + CH_W * PX + 0.85, CH_Y + 0.17, 3.5, 0.3,
     [[("t = 1.96 (p = .05)", {"bold": True, "size": 13, "color": BEAR})]])
box(s, 9.2, 1.5, 3.5, 4.3, fill=TINT)
text(s, 9.45, 1.65, 3.05, 5.0,
     [[("E15 — pre-registered, new data", {"bold": True, "size": 15, "color": NAVY})],
      [("t = 1.86 · Holm p = 0.13", {"bold": True, "size": 17})],
      [("not significant", {"size": 13, "color": MUTED})],
      [("Out-of-sample R²", {"bold": True, "size": 14})],
      [("0.5483 → 0.5485", {"size": 17})],
      [("Without TSLA", {"bold": True, "size": 14})],
      [("t = 1.19", {"size": 17})],
      [("Debate beyond no debate", {"bold": True, "size": 14})],
      [("Holm p = 0.24", {"size": 17})]], space_after=7)

# =====================================================================
# 8. Upper bound
# =====================================================================
s = content_slide(
    "Even a perfect measurement would add at most 0.9%",
    "⏱ 20 s · ≤ 45 words\n"
    "Points: noise in our readings shrinks any real effect, so we corrected for it (the TA's upper-bound question). "
    "Even noise-free, disagreement could add at most 0.88% of next-day volatility variance — less than the VIX adds, "
    "and no more than the same bound on shuffled targets.\n"
    "Source: results summary §13; prespec project/topic/2026-10-28-upper-bound-prespec.md.")
cd = CategoryChartData()
cd.categories = ["Upper bound, real data", "Upper bound, shuffled target (no effect)", "What the VIX adds (for scale)"]
cd.add_series("ΔR² (% of variance)", (0.88, 0.95, 1.16))
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.95), Inches(7.9), Inches(4.3), cd)
ch = gf.chart
style_chart(ch, 14)
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 50
pl.has_data_labels = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.number_format = '0.00"%"'
pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(16)
pl.data_labels.font.bold = True
ser = pl.series[0]
for i, col in enumerate((NAVY, GREY_BAR, AMBER)):
    ser.points[i].format.fill.solid()
    ser.points[i].format.fill.fore_color.rgb = col
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 1.4
ch.value_axis.visible = False
no_gridlines(ch.value_axis)
ch.category_axis.reverse_order = True
ch.category_axis.format.line.color.rgb = LINE
ch.category_axis.tick_labels.font.size = Pt(14)
text(s, 0.6, 1.5, 7.9, 0.45,
     [[("Share of next-day volatility variance (ΔR², one-sided 95% bound)", {"bold": True, "size": 15, "color": NAVY})]])
text(s, 0.6, 6.3, 7.9, 0.4, "E15 debate v1 · observed ΔR² = 0.03%", size=13, color=MUTED)
box(s, 8.9, 1.95, 3.8, 3.9, fill=TINT)
text(s, 9.15, 2.1, 3.35, 3.7,
     [[("How", {"bold": True, "size": 15, "color": NAVY})],
      [("corrected ΔR² = observed ÷ reliability", {"size": 14})],
      [("reliability after controls = 0.13", {"size": 14, "color": MUTED})],
      [("2,000 block-bootstrap draws", {"size": 14, "color": MUTED})],
      [("Decision", {"bold": True, "size": 15, "color": NAVY})],
      [("permutation p = 0.12", {"size": 14})],
      [("→ reading every tweet per day was not worth running", {"size": 14, "color": MUTED})]], space_after=8)

# =====================================================================
# 9. Takeaways & limitations
# =====================================================================
s = content_slide(
    "Takeaways and limitations",
    "⏱ 25 s · ≤ 55 words\n"
    "Points: (1) no predictive value beyond sentiment, on two datasets, well powered; (2) debate is not a better "
    "measuring tool and costs 3.3×; (3) day-level disagreement is hard to judge for people too. Limitations as listed. "
    "Remaining: the final report (Dec 15).\n"
    "Source: results summary §1, §15.")
tk = [
    ("1", NAVY, "Prediction", "No signal beyond sentiment, on two datasets; a perfect measure adds ≤ 0.9%"),
    ("2", AMBER, "Measurement", "Debate is not closer to humans, less stable, and costs 3.3×; one argument does as well"),
    ("3", BEAR, "The concept", "Day-level disagreement is hard to judge — for people too (ICC 0.35)"),
]
for i, (n, col, head, body) in enumerate(tk):
    x = 0.6 + i * 4.1
    box(s, x, 1.5, 3.9, 2.85, fill=TINT)
    badge(s, x + 0.3, 1.75, 0.6, n, col, size=20)
    text(s, x + 0.3, 2.5, 3.3, 0.45, [[(head, {"bold": True, "size": 19, "color": NAVY})]])
    text(s, x + 0.3, 3.0, 3.3, 1.3, body, size=15)
box(s, 0.6, 4.65, 7.9, 1.85, fill=WHITE, line=LINE)
text(s, 0.85, 4.78, 7.4, 1.9,
     [[("Limitations", {"bold": True, "size": 15, "color": BEAR})],
      [("Crowds lean bullish (92.5% of stance tweets): disagreement and sentiment are hard to separate", {})],
      [("TSLA dominates the first dataset  ·  one model family, 4-bit", {})],
      [("Human studies are small (100 tweets, 40 days)", {})]], size=14, space_after=5)
box(s, 8.8, 4.65, 3.9, 1.85, fill=AMBER_T)
text(s, 9.05, 4.78, 3.4, 1.9,
     [[("Before the final report", {"bold": True, "size": 15, "color": AMBER})],
      [("Write-up due Dec 15", {})],
      [("Context ablation: TBD", {"color": MUTED})]], size=14, space_after=5)

prs.save(OUT)
print(OUT)
