"""Builds results/trace_budget_story.pdf: a story-style report of the trace-budget study (all numbers read from results/*.csv)."""
import os, numpy as np, pandas as pd, matplotlib
from scipy.special import betainc
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether)

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(P, "results")
OUT = os.path.join(R, "trace_budget_story.pdf")
FD = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
for name, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"), ("DV-BI", "DejaVuSans-BoldOblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(name, os.path.join(FD, f)))
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-BI")

INK, MUTED, ACCENT, RULE, SOFT = colors.HexColor("#1b1b1b"), colors.HexColor("#5f5e5a"), colors.HexColor("#1f5fa8"), colors.HexColor("#d6d4cc"), colors.HexColor("#f3f2ee")
S = {"title": ParagraphStyle("t", fontName="DV-B", fontSize=21, leading=26, textColor=INK, spaceAfter=6),
     "sub": ParagraphStyle("s", fontName="DV", fontSize=11, leading=15, textColor=MUTED, spaceAfter=14),
     "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=20, textColor=ACCENT, spaceBefore=14, spaceAfter=6),
     "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, textColor=INK, spaceBefore=10, spaceAfter=4),
     "p": ParagraphStyle("p", fontName="DV", fontSize=9.6, leading=14, textColor=INK, spaceAfter=6, alignment=TA_LEFT),
     "b": ParagraphStyle("b", fontName="DV", fontSize=9.6, leading=13.5, textColor=INK, leftIndent=14, bulletIndent=4, spaceAfter=2),
     "box": ParagraphStyle("box", fontName="DV", fontSize=9.6, leading=14, textColor=INK),
     "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.3, leading=11, textColor=MUTED, spaceBefore=2, spaceAfter=10),
     "cell": ParagraphStyle("c", fontName="DV", fontSize=8, leading=10, textColor=INK),
     "cellb": ParagraphStyle("cb", fontName="DV-B", fontSize=8, leading=10, textColor=INK),
     "code": ParagraphStyle("code", fontName="DVM", fontSize=8.2, leading=11, textColor=INK, leftIndent=10, spaceAfter=6)}
W = A4[0] - 4 * cm
story = []
def p(t): story.append(Paragraph(t, S["p"]))
def h1(t): story.append(Paragraph(t, S["h1"]))
def h2(t): story.append(Paragraph(t, S["h2"]))
def bullets(items): [story.append(Paragraph(t, S["b"], bulletText="•")) for t in items]; story.append(Spacer(1, 4))
def cap(t): story.append(Paragraph(t, S["cap"]))
def box(t, title=None):
    inner = ([Paragraph(f"<b>{title}</b>", S["box"]), Spacer(1, 3)] if title else []) + [Paragraph(t, S["box"])]
    tb = Table([[inner]], colWidths=[W]); tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SOFT), ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                                                                  ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                                                  ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(tb); story.append(Spacer(1, 8))
def table(header, rows, widths=None, bold_rows=(), caption=None):
    data = [[Paragraph(str(h), S["cellb"]) for h in header]] + [[Paragraph(str(c), S["cellb"] if i in bold_rows else S["cell"]) for c in r] for i, r in enumerate(rows)]
    widths = widths or [W / len(header)] * len(header)
    t = Table(data, colWidths=[w * W / sum(widths) for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK), ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("LEFTPADDING", (0, 0), (-1, -1), 4)]))
    story.append(KeepTogether([t] + ([Paragraph(caption, S["cap"])] if caption else [Spacer(1, 8)])))
def image(fn, width=W, caption=None):
    from reportlab.lib.utils import ImageReader
    path = os.path.join(R, fn); iw, ih = ImageReader(path).getSize()
    story.append(KeepTogether([Image(path, width=width, height=width * ih / iw)] + ([Paragraph(caption, S["cap"])] if caption else [])))
f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:.4f}"; f1_ = lambda x: f"{x:.1f}"
sg = lambda x: ("+" if x >= 0 else "−") + f"{abs(x):.3f}"
ci = lambda lo, hi: f"[{sg(lo)}, {sg(hi)}]"
NAME = {"english": "English", "arabic": "Arabic", "spanish": "Spanish"}

# ---------------- data ----------------
KB = pd.read_csv(os.path.join(R, "k_budget_cost_accuracy_english.csv"))
AS = pd.read_csv(os.path.join(R, "adaptive_stopping_all_languages.csv"))
PN = pd.read_csv(os.path.join(R, "adaptive_stopping_pn_order.csv"))
KC = {"english": pd.read_csv(os.path.join(R, "k_curve_shift_aware_v2_english.csv")).assign(setting="original"),
      "arabic": pd.read_csv(os.path.join(R, "k_curve_shift_aware_v2_arabic.csv")), "spanish": pd.read_csv(os.path.join(R, "k_curve_shift_aware_v2_spanish.csv"))}
EG = pd.read_csv(os.path.join(R, "trace_budget_evidence_groups.csv")); BP = pd.read_csv(os.path.join(R, "trace_budget_predictor.csv"))
def row(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items(): m &= np.asarray(np.isclose(df[k], v) if isinstance(v, float) else (df[k] == v))
    r = df[m]; assert len(r) == 1, (kw, len(r)); return r.iloc[0]
SETS = [("english", "original"), ("arabic", "original"), ("arabic", "dedup"), ("spanish", "original")]
lab = lambda l, s: NAME[l] + ("" if l == "english" else (" (original)" if s == "original" else " (dedup)"))

# ================= title + summary =================
story += [Paragraph("How many reasoning traces does a claim need?", S["title"]),
          Paragraph("Adaptive trace budgets for numerical fact verification: what we built, what we measured, and what it means. "
                    "CheckThat! 2026 Task 2 data (English, Arabic, Spanish), 20 LLM reasoning traces per claim.", S["sub"])]
e20, eb = row(AS, language="english", setting="original", family="vote", method="fixed K", param=20.0), row(AS, language="english", setting="original", family="vote", method="Beta (Adaptive-Consistency)", param=0.95)
eo = row(AS, language="english", setting="original", family="vote", method="oracle", param=0.0)
eh = row(AS, language="english", setting="original", family="hybrid", method="Beta stop, classifier verdict", param=0.95)
ec20 = row(AS, language="english", setting="original", family="classifier", method="fixed K", param=20.0)
box(f"<b>1.</b> Macro-F1 barely moves after the first few traces. On English test, the plain vote of 1 trace scores "
    f"{f4(row(AS, language='english', setting='original', family='vote', method='fixed K', param=1.0).macro_f1)} and the vote of all 20 scores {f4(e20.macro_f1)}.<br/>"
    f"<b>2.</b> Most claims are settled after the first trace. Knowing the answer in hindsight, English needs only {eo.mean_traces:.1f} traces per claim on average to reach the 20-trace vote.<br/>"
    f"<b>3.</b> Beta stopping (Adaptive-Consistency) recovers the 20-trace result with {eb.mean_traces:.1f} traces on average "
    f"(F1 {f4(eb.macro_f1)}, {eb.saved_pct:.0f}% of traces saved). It saves 3–3.5× in every language, with no significant F1 loss.<br/>"
    f"<b>4.</b> With our v2 classifier as the verdict maker, Beta stopping still works. English: {f4(eh.macro_f1)} at {eh.mean_traces:.1f} traces vs {f4(ec20.macro_f1)} at 20 traces, "
    f"which is above the paper table's 0.597. Margin stopping, which stops when the classifier is confident, does about as well.<br/>"
    f"<b>5.</b> The reading order matters. Reading in p/n ranked order (our Recall@5 ranking) makes stopping worse, because that ranking deliberately puts minority verdicts first.<br/>"
    f"<b>6.</b> Evidence depth and diversity do not tell us in advance how many traces a claim needs. A predictor built on them is no better than chance "
    f"(AUROC ≈ 0.5), so the budget has to be decided online, from the traces themselves.", "The story in six sentences")

# ================= 1. question =================
h1("1. The question")
p("Retrieval-augmented fact-checkers usually ask an LLM for a fixed number of reasoning traces per claim (here 20) and take a vote. "
  "Every trace is an LLM call. If an easy claim is settled after 2 traces, the other 18 are wasted. If a hard claim is still unsettled after 20, it is under-served. "
  "The project scope asks four things:")
bullets(["<b>Scaling:</b> how does verification performance (Macro-F1) change with the number of traces K?",
         "<b>Interaction:</b> does the number of traces needed depend on evidence depth (how much evidence) or evidence diversity (how different the snippets are)?",
         "<b>Prediction:</b> can we predict a per-claim trace budget?",
         "<b>Goal:</b> an adaptive pipeline that matches fixed-budget accuracy at a fraction of the cost."])
h2("Data and evaluation")
p("CheckThat! 2026 Task 2. Each claim comes with retrieved evidence snippets, 20 reasoning traces (each ending in a verdict True / False / Conflicting) and a gold label. "
  "Test sets: English 2,558 claims, Arabic 511 (only True / False labels), Spanish 1,164. The metric is Macro-F1 on the test set. "
  "Every interval in this report is a 95% bootstrap interval over test claims (2,000 resamples). A difference \"vs 20 traces\" is paired: the same resampled claims are scored under both systems.")
p("<b>Reading order.</b> Unless stated otherwise, traces are read in <b>dataset order</b>: trace 1, then trace 2, and so on. That order imitates a live system, which generates traces one at a time. "
  "Section 6 tests a different order.")
p("<b>Two ways to turn traces into a verdict.</b>")
bullets(["<b>Vote:</b> the most common verdict among the traces read so far. It needs no training.",
         "<b>Classifier v2</b> (shift-aware, ours): a class-balanced logistic regression on (i) a 1024-d autoencoder code of the vote shares, (ii) an evidence-length gate "
         "(log evidence words, times the vote shares), and (iii) 128-d PCA of the claim embedding and of the mean trace embedding (Qwen3-Embedding-8B). "
         "For every K a separate model is refitted using only the first K traces, so a claim stopped at K is judged by a model that has seen K traces."])
p("<b>Two training-data settings</b> for Arabic and Spanish. In <i>original</i>, train and validation are used as released, and many test claims also appear in train. "
  "In <i>dedup</i>, those claims and repeated claims are removed from train and validation, while test is left unchanged. Vote rules are identical in both settings because they use no training data.")

# ================= 2. scaling =================
h1("2. Chapter one: how does Macro-F1 scale with the number of traces?")
p("We first read exactly K traces for every claim (\"fixed K\") and score the result for K = 1 … 20.")
rows = []
for K in [1, 2, 3, 5, 10, 15, 20]:
    r = row(KB, split="test", method="fixed", param=float(K)); rows.append([K, f4(r.macro_f1), f"[{f3(r.f1_lo)}, {f3(r.f1_hi)}]", sg(r.diff_vs_20), ci(r.diff_lo, r.diff_hi), f"{100 * r.agree_with_20:.1f}%"])
table(["K traces", "Macro-F1", "95% interval", "vs 20 traces", "interval of difference", "same verdict as 20"], rows, [1, 1, 1.4, 1, 1.6, 1.3],
      caption="Table 1. English test, vote of the first K traces (k_budget_cost_accuracy.py). No K differs significantly from 20; one trace already agrees with the 20-trace vote on 93% of claims.")
rows = []
for l, s in SETS:
    k = KC[l]; k = k[(k.setting == s) & (k.order == "given")]
    rows.append([lab(l, s)] + [f4(k[k.K == K].test_f1.iloc[0]) for K in [1, 3, 5, 10, 20]] + [f4(k[k.K == 20].vote_test_f1.iloc[0])])
table(["Language", "K=1", "K=3", "K=5", "K=10", "K=20", "vote, 20"], rows, [2, 1, 1, 1, 1, 1, 1.1],
      caption="Table 2. Classifier v2, refitted on the first K traces (k_curve_shift_aware_v2_*.py, dataset order). The curve is nearly flat from K≈5. "
              "The classifier's large lead over the vote on Arabic and Spanish comes from the claim and evidence features, not from more traces.")
image("k_budget_cost_accuracy_english.png", W * 0.92, "Figure 1. English test: Macro-F1 against the average number of traces read, for fixed K and the stopping rules of chapter 3 (vote family).")
box("More traces do not buy more Macro-F1 here. The reason is that the traces agree with each other most of the time. When they disagree, the extra traces rarely change the "
    "plurality, and when the plurality is wrong (for example, 56% of gold-Conflicting English test claims have no Conflicting trace at all), more traces cannot fix it. "
    "So the useful question is not \"how many traces in general?\" but \"which claims need more than one or two?\".", "What chapter one tells us")

# ================= 3. rules =================
h1("3. Chapter two: stopping rules, explained")
p("A stopping rule reads the traces one by one. After each trace it looks at what it has seen and decides: stop now, or read another? "
  "Easy claims should stop after 1–3 traces, and disputed claims should keep reading. We report the <b>average number of traces read</b> (the cost) and the <b>Macro-F1</b> (the quality).")
p("Notation: after k traces, <b>a</b> is the number of votes for the leading verdict, <b>b</b> is the number for the runner-up, and the verdict at that point is the leader.")
table(["Rule", "Stops when …", "Uses", "Needs training?"],
      [["Fixed K", "always after K traces", "nothing", "no"],
       ["Lead by m", "a − b ≥ m (leader is m votes ahead)", "vote gap", "no"],
       ["Beta stopping", "P(leader is truly ahead) > t", "a and b", "no"],
       ["Lossless", "a − b > (traces still unread): the result can no longer change", "vote gap and remaining traces", "no"],
       ["Margin stopping", "classifier's p_top − p_second ≥ τ", "classifier probabilities", "yes"],
       ["Hybrid", "Beta stopping decides when; the classifier gives the verdict", "a, b + classifier", "yes"],
       ["Oracle", "first K after which the answer never changes", "all 20 traces (hindsight)", "—"]],
      [1.2, 3.2, 1.8, 1], caption="Table 3. The stopping rules studied (adaptive_stopping_all_languages.py). The oracle is not usable in practice. It shows the smallest possible cost.")

h2("3.1 Beta stopping (Adaptive-Consistency, Aggarwal et al., EMNLP 2023)")
p("<b>The idea.</b> Think of each new trace as a coin flip between the current leader and the runner-up. Let p be the true (unknown) probability that a trace "
  "votes for the leader rather than the runner-up. If we kept sampling forever, the leader would win exactly when p > 0.5. "
  "After seeing a votes for the leader and b for the runner-up, how sure can we be that p > 0.5?")
p("<b>The maths.</b> Start with a flat prior on p (every value between 0 and 1 equally likely). After a successes and b failures, Bayes' rule gives the posterior "
  "distribution Beta(a+1, b+1). The confidence is the share of that posterior lying above 0.5:")
story.append(Paragraph("confidence = P(p &gt; 0.5 | a, b) = 1 − I<sub>0.5</sub>(a+1, b+1)", S["code"]))
p("where I is the regularised incomplete Beta function (scipy's <font name='DVM'>betainc</font>). An equivalent, easy-to-check form is "
  "P(Binomial(a+b+1, ½) ≤ a). The rule: <b>stop at the first trace where confidence &gt; t</b>, with t ∈ {0.80, 0.90, 0.95, 0.99}. "
  "If that never happens, read all 20. The verdict is the leader at the stopping point.")
ex = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (4, 1), (5, 1), (6, 1), (5, 3), (7, 5), (3, 3)]
rows = []
for a, b in ex:
    c = 1 - betainc(a + 1.0, b + 1.0, 0.5); stops = [t for t in [0.8, 0.9, 0.95, 0.99] if c > t]
    rows.append([f"{a} – {b}", a - b, f"{c:.3f}", ", ".join(f"{t:g}" for t in stops) if stops else "none"])
table(["votes leader – runner-up", "gap a − b", "confidence", "stops at thresholds t ="], rows, [1.6, 1, 1, 1.8],
      caption="Table 4. Worked values of the Beta confidence. With no dissent, confidence = 1 − 0.5^(a+1), so t = 0.95 needs 4 unanimous traces and t = 0.99 needs 6. "
              "A tie always gives exactly 0.5, so the rule never stops on a tie.")
p("<b>How it differs from \"lead by m\".</b> Lead-by-m looks only at the gap a − b. Beta looks at both counts. One dissenting vote costs a lot: 4–0 stops at t = 0.95, "
  "but 4–1 does not (0.891), and with one dissent the rule needs 6–1. Roughly, the gap needed at t = 0.95 grows like 1.645·√(a+b+1). "
  "So Beta is <b>lenient on clean unanimity and strict on contested claims</b>, which is exactly the behaviour we want for saving traces.")
p("<b>Details of our implementation.</b> Only votes for label classes count (for Arabic, a Conflicting trace is ignored because Arabic gold labels are only True / False). "
  "Only the top two classes enter the formula, so a third class is ignored. Ties for the lead go to the first class in the order False, True, Conflicting.")
box("(1) The model assumes the traces are independent draws, as when an LLM is sampled at temperature. Our traces are pre-generated and read in dataset order, so the confidence is an "
    "approximation. (2) The confidence is about the <i>generator</i>, not the truth. It says the leader would stay ahead under more sampling, not that the leader is correct. "
    "A model that is confidently wrong stops just as fast. (3) That is why its natural reference is the 20-trace vote, and why it cannot improve F1, only cost.", "Caveats to state in the paper")

h2("3.2 Margin stopping (classifier confidence)")
p("<b>The idea.</b> Instead of looking at vote counts, ask the trained classifier how sure it is. After K traces, classifier v2 (refitted for that K) outputs probabilities over the classes. "
  "The <b>margin</b> is the top probability minus the second-highest:")
story.append(Paragraph("margin(K) = p<sub>top</sub>(K) − p<sub>second</sub>(K)", S["code"]))
p("For example, (0.90, 0.07, 0.03) gives margin 0.83, which is confident. (0.45, 0.40, 0.15) gives margin 0.05, which is unsure. "
  "<b>Rule: stop at the first K where margin(K) ≥ τ</b> and output the classifier's top class at that K. If no K qualifies, read all 20.")
p("<b>Choosing τ without test labels.</b> We compute the margins of the validation claims for every K, pool them, and take their 20th, 40th, 60th, 80th and 90th percentiles as candidate τ values. "
  "A low percentile gives a small τ, so most claims stop early. A high percentile gives a large τ, so most claims read many traces. The test labels are never used to set τ.")
p("<b>Why margin is a sensible signal.</b> The margin is a good error detector. On English test, claims with a low margin are much more often wrong: AUROC 0.74 for separating wrong from right "
  "predictions (k_curve_shift_aware_v2_english.csv). It is also 0.85 for Arabic and 0.77 for Spanish, original setting. "
  "So a confident classifier is usually a correct one, and it is safe to stop.")
p("<b>How it differs from Beta.</b> Beta uses the votes and no training. Margin uses the classifier's probabilities, which also include the claim, the evidence length and the trace embeddings. "
  "A claim with a 2–1 vote can still have a confident classifier, and a unanimous vote can still leave the classifier unsure, for instance when long evidence makes unanimous True votes less trustworthy. "
  "Its weaknesses: logistic-regression probabilities can be overconfident, and a live system would need one trained classifier per K.")
h2("3.3 Hybrid: Beta decides when, the classifier decides what")
p("The hybrid stops at the same point as Beta stopping, but its answer is the classifier's verdict at that K, not the plurality vote. "
  "It combines the cheap, training-free stopping signal with the stronger verdict maker. Its reference is the classifier at K = 20.")

# ================= 4. results =================
h1("4. Chapter three: results of the stopping rules")
h2("4.1 Vote family, English (test and train)")
rows = []
for sp in ["test", "train"]:
    for m, prm in [("fixed", 20.0), ("beta", 0.9), ("beta", 0.95), ("beta", 0.99), ("lead", 3.0), ("lead", 4.0), ("lossless", 0.0), ("oracle", 0.0)]:
        r = row(KB, split=sp, method=m, param=prm)
        nm = {"fixed": "fixed K = 20", "beta": f"Beta t = {prm:g}", "lead": f"lead m = {prm:g}", "lossless": "lossless", "oracle": "oracle (hindsight)"}[m]
        rows.append([sp, nm, f1_(r.mean_traces), f"{r.saved_pct:.0f}%", f4(r.macro_f1), sg(r.diff_vs_20), ci(r.diff_lo, r.diff_hi), f"{100 * r.agree_with_20:.1f}%"])
table(["split", "rule", "avg traces", "saved", "Macro-F1", "vs 20", "interval", "same verdict as 20"], rows, [0.7, 1.5, 0.9, 0.8, 0.9, 0.8, 1.5, 1.2],
      caption="Table 5. English, vote family. Beta at t = 0.95 matches the 20-trace vote on 99.8% of test claims while reading 5.7 traces. "
              "Lossless gives an exact guarantee but only saves about 40%. Train claims are harder (oracle 2.7 vs 1.8 traces), so every rule reads more there.")
h2("4.2 All languages at a glance")
rows = []
for l, s in SETS:
    g = lambda **kw: row(AS, language=l, setting=s, **kw)
    v20, b95, ls, orc = g(family="vote", method="fixed K", param=20.0), g(family="vote", method="Beta (Adaptive-Consistency)", param=0.95), g(family="vote", method="lossless", param=0.0), g(family="vote", method="oracle", param=0.0)
    rows.append([lab(l, s), f4(v20.macro_f1), f"{f4(b95.macro_f1)} @ {f1_(b95.mean_traces)}", ci(b95.diff_lo, b95.diff_hi), f1_(ls.mean_traces), f1_(orc.mean_traces), f"{20 / b95.mean_traces:.1f}×"])
table(["Language", "vote, 20 traces", "Beta 0.95: F1 @ traces", "diff vs 20 (interval)", "lossless traces", "oracle traces", "Beta saving"], rows, [1.5, 0.9, 1.4, 1.9, 0.9, 0.8, 0.8],
      caption="Table 6. Vote family, all languages, dataset order. The pattern is the same everywhere: the oracle needs about 2 traces, Beta at t = 0.95 needs about 6 and loses nothing, "
              "and lossless needs about 12. (Arabic dedup gives identical vote numbers, since votes use no training data.)")
h2("4.3 Classifier family: margin stopping and the hybrid")
rows = []
for l, s in SETS:
    g = lambda **kw: AS[(AS.language == l) & (AS.setting == s) & np.all([AS[k] == v for k, v in kw.items()], axis=0)]
    c20 = g(family="classifier", method="fixed K").query("param == 20").iloc[0]
    rows.append([lab(l, s), "classifier, 20 traces", "20.0", f4(c20.macro_f1), "—"])
    for t in [0.9, 0.95]:
        r = g(family="hybrid").query(f"abs(param - {t}) < 1e-9").iloc[0]
        rows.append(["", f"hybrid, Beta t = {t:g}", f1_(r.mean_traces), f4(r.macro_f1), f"{sg(r.diff_vs_ref)} {ci(r.diff_lo, r.diff_hi)}"])
    for _, r in g(family="classifier", method="margin stop").sort_values("mean_traces").iloc[1:4].iterrows():
        rows.append(["", f"margin, τ = {r.param:.2f}", f1_(r.mean_traces), f4(r.macro_f1), f"{sg(r.diff_vs_ref)} {ci(r.diff_lo, r.diff_hi)}"])
    rows.append(["", "oracle (hindsight)", f1_(g(family="classifier", method="oracle").iloc[0].mean_traces), f4(c20.macro_f1), "—"])
table(["Language", "rule", "avg traces", "Macro-F1", "vs classifier at 20 (interval)"], rows, [1.5, 1.6, 0.9, 0.9, 2.1],
      caption="Table 7. Classifier v2 with adaptive stopping. Neither rule loses significantly against reading all 20 traces, except one borderline case (Spanish hybrid t = 0.90). "
              "Margin stopping and the hybrid are about equally good. Margin is cheaper on Arabic (4.1 traces for 0.919).")
image("adaptive_stopping_all_languages.png", W, "Figure 2. Macro-F1 against average traces read (log scale), dataset order, test. Blue is the vote, orange is classifier v2, green is the hybrid, and stars are the hindsight oracle. "
      "Every curve is flat to the right of about 5 traces.")
box("Adaptive stopping does what the scope asks: it matches fixed-budget accuracy at a fraction of the cost. "
    f"For English, the hybrid reaches {f4(eh.macro_f1)} with {eh.mean_traces:.1f} traces (classifier at 20: {f4(ec20.macro_f1)}). "
    "The savings are 3–3.5× at t = 0.95 and 4–5× at t = 0.90. "
    "The gap to the oracle (about 2 traces) shows there is still room: a perfect stopping rule would save about 10×.", "What chapter three tells us")

# ================= 5. comparison =================
h1("5. How this compares with other work")
h2("5.1 With the Adaptive-Consistency paper")
p("Aggarwal et al. (EMNLP 2023) report that Adaptive-Consistency reduces the sample budget by <b>up to 7.9×</b> with an average accuracy drop below 0.1%, "
  "over 17 reasoning and code datasets and 3 LLMs. Our savings at t = 0.95 are 3.0–3.5×, and 4–5× at t = 0.90, also with no significant loss. "
  "That fits a typical case of theirs rather than their best case. Two reasons: our metric is Macro-F1 over 2–3 classes, not accuracy, "
  "and we read pre-generated traces in a fixed order instead of sampling fresh ones.")
h2("5.2 With the numbers in our paper's table")
cmp = pd.read_csv(os.path.join(R, "comparison_with_paper.csv"))
pt = {"english": 0.597, "arabic": 0.9771, "spanish": 0.6981}
rows = []
for l in ["english", "arabic", "spanish"]:
    h = row(AS, language=l, setting="original", family="hybrid", method="Beta stop, classifier verdict", param=0.95)
    c = row(AS, language=l, setting="original", family="classifier", method="fixed K", param=20.0)
    v = row(AS, language=l, setting="original", family="vote", method="fixed K", param=20.0)
    rows.append([NAME[l], f"{pt[l]:.4f}", f4(c.macro_f1), f"{f4(h.macro_f1)} @ {f1_(h.mean_traces)}", f4(v.macro_f1)])
table(["Language", "paper table (old MLP)", "v2, 20 traces", "v2 + Beta 0.95: F1 @ traces", "vote, 20 traces"], rows, [1, 1.3, 1, 1.6, 1],
      caption="Table 8. Original training data. The Arabic and Spanish paper numbers were the best of 10 MLP configurations chosen on the test set, so they are optimistic. "
              "Chosen on validation, the old MLP gives 0.955 (Arabic). Adaptive stopping itself costs almost nothing relative to v2.")

# ================= 6. p/n order =================
h1("6. Chapter four: does the reading order matter? (p/n ranked order)")
p("Our Recall@5 ranker orders traces by verdict group, ranking groups by p(label) / group size. We asked: if traces are read in that order instead of dataset order, do the stopping rules improve? "
  "The p/n ranking is fitted on each setting's own training data (out-of-fold for train), and for each K the classifier is refitted on the top-K p/n traces "
  "(<font name='DVM'>adaptive_stopping_all_languages.py --pn</font>).")
rows = []
for l, s in SETS:
    for fam, meth, nm in [("vote", "Beta (Adaptive-Consistency)", "vote, Beta 0.95"), ("hybrid", "Beta stop, classifier verdict", "hybrid, Beta 0.95")]:
        a, b = row(AS, language=l, setting=s, family=fam, method=meth, param=0.95), row(PN, language=l, setting=s, family=fam, method=meth, param=0.95)
        rows.append([lab(l, s), nm, f"{f4(a.macro_f1)} @ {f1_(a.mean_traces)}", f"{f4(b.macro_f1)} @ {f1_(b.mean_traces)}", f"{sg(b.diff_vs_ref)} {ci(b.diff_lo, b.diff_hi)}"])
table(["Language", "rule", "dataset order: F1 @ traces", "p/n order: F1 @ traces", "p/n vs its 20-trace reference"], rows, [1.5, 1.3, 1.5, 1.5, 1.9],
      caption="Table 9. Dataset order vs p/n order at t = 0.95. With the vote, p/n is worse in every language. With the classifier, it is worse on English and Spanish. "
              "It only looks better on Arabic, for the reason below.")
image("adaptive_stopping_pn_order.png", W, "Figure 3. The same plot as Figure 2, with traces read in p/n ranked order.")
box("(1) p/n deliberately puts <b>small minority groups first</b>, because one top-5 slot in a group of 2 buys more Recall@5 than one in a group of 18. For stopping this is the worst order: "
    "the first 2–4 traces often share a minority verdict, Beta sees a unanimous early lead, and stops on the wrong answer. "
    "(2) The Arabic \"gain\" is <b>information leaking from the future</b>. The p/n order is computed from all 20 verdicts, so which trace comes first already encodes the full vote. "
    "This is why the Arabic classifier on the top 1 p/n trace (0.935) beats the classifier on all 20 (0.915). "
    "(3) For the same reason, p/n reading <b>saves no LLM calls</b>: all 20 traces must exist before they can be ranked.", "Why the p/n order fails as a reading order")
p("<b>Lesson:</b> a ranking that is optimal for Recall@5 is a bad reading order for stopping. Keep p/n for Recall@5 and dataset (generation) order for budgets. "
  "The lossless rule still reproduces the 20-trace vote exactly in p/n order, because its guarantee holds in any order.")

# ================= 7. evidence =================
h1("7. Chapter five: evidence depth, evidence diversity and the budget")
p("Do claims with more evidence, or with more varied evidence, need more traces? We split the test claims of each language into thirds by:")
bullets(["<b>Evidence depth:</b> total words over all evidence snippets of the claim.",
         "<b>Evidence diversity:</b> 1 − (mean pairwise word-overlap, Jaccard, between the claim's snippets). It is near 1 when the snippets talk about different things and lower when they repeat each other. "
         "Claims with fewer than 2 snippets form their own group."])
p("For each group we report the vote Macro-F1 at several K, the hindsight oracle budget, the share of claims whose vote changes after the first trace (\"need &gt; 1\"), and the traces read by Beta at 0.95 "
  "(trace_budget_evidence.py, vote family, dataset order).")
rows = []
for l in ["english", "arabic", "spanish"]:
    for gname in ["evidence depth (words)", "evidence diversity"]:
        for _, r in EG[(EG.language == l) & (EG.grouping == gname)].iterrows():
            rng = "" if r.group == "fewer than 2 snippets" else (f"{r.range_lo:.0f}–{r.range_hi:.0f}" if "depth" in gname else f"{r.range_lo:.2f}–{r.range_hi:.2f}")
            rows.append([NAME[l], "depth" if "depth" in gname else "diversity", f"{r.group} {('(' + rng + ')') if rng else ''}", int(r.n_claims),
                         f3(r.f1_K1), f3(r.f1_K5), f3(r.f1_K20), f"{r.oracle_mean:.2f}", f"{100 * r.share_need_gt1:.0f}%", f1_(r.beta95_mean)])
table(["Lang.", "by", "group (range)", "claims", "F1 K=1", "F1 K=5", "F1 K=20", "oracle traces", "need &gt; 1", "Beta 0.95 traces"], rows,
      [0.85, 0.95, 2.0, 0.75, 0.65, 0.65, 0.7, 0.75, 0.65, 0.8],
      caption="Table 10. Test claims grouped by evidence depth and diversity. Macro-F1 inside small groups is noisy (Arabic groups have about 170 claims).")
box("<b>English and Spanish:</b> neither depth nor diversity changes the budget. The oracle needs 1.7–2.1 traces in every group, and Beta reads about 5.6–6.1 everywhere. "
    "Deep evidence goes with <i>lower</i> F1 (English 0.559 for the deepest third vs 0.607 for the shallowest), but more traces do not fix that: F1 at K=1 and K=20 are about the same within every group. "
    "<b>Arabic</b> is the exception. The shallowest third (≤ 111 words) and the most diverse third are harder: the oracle needs 2.9 and 2.8 traces vs 1.6–1.7, "
    "22% and 19% of claims need more than one trace, and Beta automatically reads more there (8.0 vs 6.0 traces). "
    "So where evidence does matter, an online rule like Beta already adapts to it, without being told.", "What chapter five tells us")

# ================= 8. predictor =================
h1("8. Chapter six: can we predict the budget before generating any trace?")
p("Beta and margin stopping decide <i>online</i>: they need to see traces first. A cheaper idea is to decide the budget <i>before</i> calling the LLM, from the claim and evidence alone. "
  "We trained a logistic regression on train + validation to predict whether a claim is <b>hard</b> (its vote changes after the first trace, i.e. oracle budget &gt; 1). "
  "It uses only pre-generation features: number of snippets, log evidence words, evidence diversity, log claim length and the count of numbers in the claim.")
p("<b>Policy:</b> the share q of test claims with the highest predicted risk read 20 traces, and the rest read 3. We compare it at the same average cost with (a) choosing the same share <i>at random</i> "
  "(mean of 50 draws) and (b) fixed K.")
rows = []
for l in ["english", "arabic", "spanish"]:
    for _, r in BP[BP.language == l].iterrows():
        rows.append([NAME[l] if r.q_hard == 0.1 else "", f"{100 * r.q_hard:.0f}%", f1_(r.mean_traces), f4(r.f1_predicted_budget), f4(r.f1_random_budget), f"{f4(r.f1_fixed_K)} (K={r.fixed_K_same_cost})",
                     f"{100 * r.recall_of_hard:.0f}%", f"{r.auroc_hard:.2f}" if r.q_hard == 0.1 else ""])
table(["Language", "share given 20", "avg traces", "F1 predicted budget", "F1 random budget", "F1 fixed K, same cost", "hard claims caught", "AUROC (hard)"], rows,
      [1, 0.9, 0.8, 1.1, 1.1, 1.3, 1, 0.9],
      caption="Table 11. Budget predicted from claim and evidence features (trace_budget_predictor.csv). The predictor catches about as many hard claims as a random choice would, "
              "and its F1 matches the random allocation and fixed K.")
EN, AR = row(BP, language="english", q_hard=0.1), row(BP, language="arabic", q_hard=0.1)
box(f"No. Evidence and claim features do not predict which claims are hard. AUROC is {EN.auroc_hard:.2f} for English, {row(BP, language='spanish', q_hard=0.1).auroc_hard:.2f} for Spanish and {AR.auroc_hard:.2f} for Arabic. "
    f"For Arabic it is below 0.5 because the relation flips between train and test: {100 * AR.hard_share_train:.0f}% of Arabic train claims are hard vs {100 * AR.hard_share_test:.0f}% of test claims. "
    "English test evidence is also far longer than train (median 1,610 vs 80 words), so a predictor trained on train cannot transfer. "
    "Difficulty shows up in the <b>traces themselves</b> (whether they disagree), which is exactly what Beta and margin stopping read. "
    "Conclusion: predict the budget online, from the first few traces, not offline from the evidence.", "What chapter six tells us")

# ================= 9. checklist =================
h1("9. Scope checklist: what we have implemented")
table(["Scope item", "Status", "Where", "Main finding"],
      [["Macro-F1 vs number of traces (K-curves)", "done: EN, AR, ES; vote and classifier v2; dataset and p/n order", "k_budget_cost_accuracy.py, k_curve_shift_aware_v2_english.py, shift_aware_v2_arabic_spanish.py", "flat after about 3–5 traces"],
       ["Stopping rules: fixed K, lead m, Beta, lossless, oracle", "done: all languages, both data settings", "adaptive_stopping_all_languages.py", "Beta 0.95 saves 3–3.5× at no significant loss"],
       ["Classifier-based stopping: margin, hybrid", "done", "adaptive_stopping_all_languages.py", "equal to the classifier at 20 traces with about 4–7 traces"],
       ["Reading-order study (p/n vs dataset order)", "done", "adaptive_stopping_all_languages.py --pn", "p/n order hurts stopping and saves no calls"],
       ["Interaction with evidence depth and diversity", "done (vote family, descriptive)", "trace_budget_evidence.py", "no effect on EN / ES; AR: shallow or diverse evidence needs more traces"],
       ["Per-claim budget prediction", "done: offline predictor (negative) and online rules (positive)", "trace_budget_evidence.py; margin / Beta", "offline AUROC ≈ 0.5; online rules work"],
       ["Shift-aware verdict classifier (v2)", "done", "shift_aware_classifier_v2_english.py, shift_aware_v2_arabic_spanish.py", "EN 0.616 vs vote 0.595"],
       ["Comparison with the Adaptive-Consistency paper", "done", "this report, section 5", "3–5× here vs up to 7.9× there"],
       ["Fresh sampling with a live LLM (real cost, i.i.d. traces)", "pilot only (Claude API traces, CLEF 2025 claims)", "separate pilot notebook", "not yet part of these results"]],
      [2, 1.7, 2.2, 1.9], caption="Table 12. Status of every item in the project scope.")
h2("Results files")
bullets(["results/k_budget_cost_accuracy_english.csv / .png: Table 1, Table 5, Figure 1",
         "results/k_curve_shift_aware_v2_{english,arabic,spanish}.csv / .png: Table 2",
         "results/adaptive_stopping_all_languages.csv / .png: Tables 6–8, Figure 2",
         "results/adaptive_stopping_pn_order.csv / .png: Table 9, Figure 3",
         "results/trace_budget_evidence_groups.csv and trace_budget_predictor.csv: Tables 10–11",
         "this report: my_scripts/make_trace_budget_report.py → results/trace_budget_story.pdf"])

# ================= 10. limitations =================
h1("10. Limitations and next steps")
bullets(["<b>Pre-generated traces.</b> All savings are counted in traces read, not in measured LLM calls or tokens. The traces were generated in advance and read in dataset order. "
         "A live run that samples traces one at a time (the Claude API pilot) would show the real cost and test the independence assumption behind Beta.",
         "<b>The hindsight gap.</b> The oracle needs about 2 traces and Beta about 6. A better online signal for the first 2–3 traces (for example the classifier margin after 1 trace, or trace-level "
         "evidence grounding of the numbers) could close part of that gap.",
         "<b>Distribution shift.</b> English test evidence is far longer than train (about 7 vs 3 snippets) and test traces are more reliable, so validation-tuned thresholds may not transfer. "
         "The margin τ values are taken from validation quantiles for this reason, but shift remains the main risk.",
         "<b>Data leakage in the original Arabic and Spanish setting.</b> Many test claims occur verbatim in train. Report the dedup numbers next to them. "
         "Spanish dedup is unstable (the classifier at 20 traces scores 0.47, below the vote's 0.57), so its classifier-family numbers should not be cited.",
         "<b>Evidence analysis is descriptive.</b> Groups are thirds of each test set, and per-group Macro-F1 is noisy for Arabic.",
         "<b>Macro-F1 ceiling.</b> No stopping rule can raise F1 above what the traces contain. Gains in F1 must come from new information (claim and evidence encoders), not from reading more traces."])
p("<b>Reference.</b> P. Aggarwal, A. Madaan, Y. Yang, Mausam. \"Let's Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs.\" EMNLP 2023, pp. 12375–12396.")

def on_page(c, doc):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.2 * cm, "Adaptive trace budgets: study report"); c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}"); c.restoreState()
doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="How many reasoning traces does a claim need?", author="")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page); print(OUT)
