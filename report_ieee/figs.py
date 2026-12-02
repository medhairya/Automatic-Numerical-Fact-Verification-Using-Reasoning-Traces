"""Figures for the IEEE-style project report. All numbers read from results/*.csv or copied from logged outputs."""
import os, numpy as np, pandas as pd, matplotlib
from scipy.special import betainc
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = r"e:/Projects/Automatic Numerical Fact Verification Using Reasoning Traces"
R = os.path.join(P, "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, MUTED, GRID, AXIS = "#191919", "#444444", "#666666", "#e3e3e3", "#bdbdbd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.linewidth": 0.6, "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
COL, FULL = 3.45, 7.1
def style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)
def save(fig, name): fig.savefig(os.path.join(OUT, name)); fig.savefig(os.path.join(OUT, "png_" + name.replace(".pdf", ".png")), dpi=200); plt.close(fig); print("saved", name)

# ---------------- Fig: distribution shift ----------------
langs = ["English", "Arabic", "Spanish"]
evw = {"English": [80, 108, 1610], "Arabic": [131, 130, 119], "Spanish": [707, 722, 1770]}
tacc = {"English": [0.480, 0.492, 0.764], "Arabic": [0.694, 0.697, 0.677], "Spanish": [0.650, 0.634, 0.721]}
punt = {"English": [0.319, 0.382, 0.825], "Arabic": [0.796, 0.817, 0.800], "Spanish": [0.178, 0.119, 0.569]}
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95))
x = np.arange(3); w = 0.26
for ax, data, title, yl, log in [(axes[0], evw, "(a) Median evidence words per claim", "words (log scale)", True),
                                 (axes[1], tacc, "(b) Per-trace accuracy (verdict = gold)", "share of traces", False),
                                 (axes[2], punt, "(c) P(gold = True | all traces say True)", "probability", False)]:
    style(ax)
    for j, (sp, c) in enumerate(zip(["train", "val", "test"], [BLUE, ORANGE, AQUA])):
        vals = [data[l][j] for l in langs]
        b = ax.bar(x + (j - 1) * w, vals, w - 0.03, color=c, label=sp, zorder=3)
    if log: ax.set_yscale("log"); ax.set_ylim(50, 3000)
    else: ax.set_ylim(0, 1)
    ax.set_xticks(x); ax.set_xticklabels(langs); ax.set_title(title, loc="left"); ax.set_ylabel(yl)
    for j in range(3):
        for i, l in enumerate(langs):
            v = data[l][j]; ax.text(i + (j - 1) * w, v * (1.08 if log else 1) + (0 if log else 0.015), f"{v:.0f}" if log else f"{v:.2f}"[1:],
                                     ha="center", va="bottom", fontsize=5.3, color=INK2)
axes[1].legend(frameon=False, ncol=3, loc="upper left", fontsize=6.5)
save(fig, "fig_shift.pdf")

# ---------------- Fig: Beta confidence heatmap ----------------
A, Bv = np.arange(1, 9), np.arange(0, 5)
conf = np.array([[1 - betainc(a + 1.0, b + 1.0, 0.5) if a >= b else np.nan for a in A] for b in Bv])
fig, ax = plt.subplots(figsize=(COL, 1.75))
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#9cc3ef", "#257de0", "#0d3f7a"])
im = ax.imshow(conf, cmap=cm, vmin=0.5, vmax=1.0, aspect="auto")
for i, b in enumerate(Bv):
    for j, a in enumerate(A):
        v = conf[i, j]
        if np.isnan(v): continue
        stop = v > 0.95
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6, color="white" if v > 0.9 else INK, fontweight="bold" if stop else "normal")
        if stop: ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=0.8))
ax.set_xticks(range(len(A))); ax.set_xticklabels(A); ax.set_yticks(range(len(Bv))); ax.set_yticklabels(Bv)
ax.set_xlabel("$a$ = votes for the leading verdict"); ax.set_ylabel("$b$ = votes for runner-up")
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(length=0, labelsize=6)
cb.set_label("confidence $1-I_{0.5}(a{+}1,b{+}1)$", fontsize=6.5)
save(fig, "fig_beta.pdf")

# ---------------- Fig: K-curves (fixed K) ----------------
S = pd.read_csv(os.path.join(R, "adaptive_stopping_all_languages.csv"))
fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95))
for ax, (lang, ttl) in zip(axes, [("english", "(a) English"), ("arabic", "(b) Arabic, original"), ("spanish", "(c) Spanish, original")]):
    style(ax)
    r = S[(S.language == lang) & (S.setting == "original") & (S.method == "fixed K")]
    for fam, c, lab, mk in [("vote", BLUE, "Majority vote of first $K$", "o"), ("classifier", ORANGE, "v2 refitted on first $K$", "s")]:
        a = r[r.family == fam].sort_values("param")
        ax.fill_between(a.param, a.ci_lo, a.ci_hi, color=c, alpha=0.12, lw=0)
        ax.plot(a.param, a.macro_f1, color=c, marker=mk, ms=2.6, label=lab)
    ax.set_title(ttl, loc="left"); ax.set_xlabel("traces read per claim, $K$"); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.5)
axes[0].set_ylabel("test Macro-F1"); axes[0].legend(frameon=False, loc="lower right")
save(fig, "fig_kcurve.pdf")

# ---------------- Fig: stopping rules cost / quality ----------------
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.45))
SPEC = [("vote", "fixed K", BLUE, "-", "", "Fixed $K$ (vote)"),
        ("vote", "lead m votes", BLUE, ":", "s", "Lead by $m$ (vote)"),
        ("vote", "Beta (Adaptive-Consistency)", BLUE, "--", "D", "Beta stopping (vote)"),
        ("classifier", "fixed K", ORANGE, "-", "", "Fixed $K$ (v2)"),
        ("classifier", "margin stop", ORANGE, "--", "^", "Margin stopping (v2)"),
        ("hybrid", "Beta stop, classifier verdict", AQUA, "--", "D", "Hybrid (Beta when, v2 what)")]
for ax, (lang, ttl) in zip(axes, [("english", "(a) English"), ("arabic", "(b) Arabic, original"), ("spanish", "(c) Spanish, original")]):
    style(ax, "both")
    r = S[(S.language == lang) & (S.setting == "original")]
    for fam, meth, c, ls, mk, lab in SPEC:
        a = r[(r.family == fam) & (r.method == meth)].sort_values("mean_traces")
        ax.plot(a.mean_traces, a.macro_f1, color=c, ls=ls, marker=mk or None, ms=3.2, lw=1.5 if ls == "-" else 1.1, label=lab)
    for fam, c, lab in [("vote", BLUE, "Oracle (vote)"), ("classifier", ORANGE, "Oracle (v2)")]:
        o = r[(r.family == fam) & (r.method == "oracle")].iloc[0]
        ax.scatter([o.mean_traces], [o.macro_f1], marker="*", s=70, color=c, edgecolor=INK, lw=0.5, zorder=5, label=lab)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 20]); ax.set_xticklabels(["1", "2", "3", "5", "10", "20"]); ax.minorticks_off(); ax.set_xlim(0.9, 22)
    ax.set_title(ttl, loc="left"); ax.set_xlabel("average traces read per claim (log)")
axes[0].set_ylabel("test Macro-F1")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=6.8)
save(fig, "fig_stopping.pdf")

# ---------------- Fig: English model evolution ----------------
rows = [("ECIR MLP, config chosen on val.", 0.4937, None, None, GRAY),
        ("ECIR MLP, best config on test", 0.5971, None, None, GRAY),
        ("Majority vote of 20 traces", 0.5953, 0.5733, 0.6168, BLUE),
        ("v1: votes + gate + PCA-64", 0.6030, 0.5832, 0.6237, ORANGE),
        ("v2: AE-1024 + gate + PCA-128", 0.6155, 0.5939, 0.6394, ORANGE),
        ("Gemini Decision-1, after traces", 0.6177, None, None, AQUA),
        ("Gemini Decision-1, evidence only", 0.6453, None, None, AQUA)]
fig, ax = plt.subplots(figsize=(COL, 2.0)); style(ax, "x")
for i, (n, v, lo, hi, c) in enumerate(rows):
    y = len(rows) - 1 - i
    if lo is not None: ax.plot([lo, hi], [y, y], color=c, lw=1.2, alpha=0.6)
    ax.scatter([v], [y], color=c, s=22, zorder=3, edgecolor="white", lw=0.6)
    ax.text(v + 0.004 if hi is None else hi + 0.004, y, f"{v:.3f}", va="center", fontsize=6.3, color=INK2)
ax.axvline(0.6150, color=INK, lw=0.7, ls=":")
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.6)
ax.set_xlim(0.47, 0.68); ax.set_ylim(-0.6, len(rows) - 0.1); ax.set_xlabel("English test Macro-F1 (bars: 95% bootstrap interval)", fontsize=7.5)
save(fig, "fig_models.pdf")

# ---------------- Fig: v2 ablation validation vs test ----------------
V2 = pd.read_csv(os.path.join(R, "shift_aware_classifier_v2_english.csv"))
lab = {"PCA 64": "PCA-64", "PCA 128": "PCA-128", "PCA 256": "PCA-256", "PCA 512": "PCA-512", "verdict = Duplication_1024": "Dup-1024",
       "verdict = AE_1024": "AE-1024 (v2)", "verdict = Projection_1024": "Proj-1024", "+ disagreement": "+disagr.", "+ vote margin": "+margin",
       "+ disagreement + vote margin": "+disagr.+margin", "all changes, verdict = Duplication_1024": "all, Dup", "all changes, verdict = AE_1024": "all, AE",
       "all changes, verdict = Projection_1024": "all, Proj"}
fig, ax = plt.subplots(figsize=(COL, 2.3)); style(ax, "both")
for _, r in V2.iterrows():
    c = ORANGE if r.model == "verdict = AE_1024" else (BLUE if r.model.startswith("PCA") else (AQUA if "verdict" in r.model else GRAY))
    ax.scatter(r.val_f1, r.test_f1, color=c, s=20, zorder=3, edgecolor="white", lw=0.5)
    OFF = {"+margin": (-0.0005, -0.0012, "right"), "Proj-1024": (-0.0005, 0.0003, "right"), "+disagr.": (0.0004, 0.0004, "left"),
           "+disagr.+margin": (-0.0004, -0.0019, "right"), "PCA-64": (-0.0005, 0.0003, "right"), "all, Proj": (-0.0005, -0.0004, "right"),
           "all, AE": (0.0005, -0.0004, "left"), "all, Dup": (0.0005, -0.0004, "left"), "PCA-256": (0.0005, -0.0004, "left"),
           "Dup-1024": (0.0005, -0.0004, "left"), "PCA-128": (0.0005, 0.0002, "left"), "AE-1024 (v2)": (0.0006, -0.0002, "left"), "PCA-512": (0.0005, 0.0002, "left")}
    dx, dy, ha = OFF[lab[r.model]]
    ax.text(r.val_f1 + dx, r.test_f1 + dy, lab[r.model], fontsize=5.6, color=INK2, ha=ha)
ax.axhline(0.5953, color=INK, lw=0.7, ls=":"); ax.text(0.5725, 0.5962, "majority vote (test)", fontsize=6, color=INK2)
ax.set_xlabel("validation Macro-F1"); ax.set_ylabel("test Macro-F1"); ax.set_xlim(0.568, 0.597)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l, ms=4) for c, l in [(BLUE, "step 1: PCA size"), (AQUA, "step 2: verdict block"), (GRAY, "steps 3-4: disagr. / margin"), (ORANGE, "chosen v2")]],
          frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "fig_v2_ablation.pdf")

# ---------------- Fig: Recall@5 ranking methods ----------------
meth = ["Random order", "Majority verdict first", "Gemini trace score", "Dataset order", "Claim-trace cosine", "Minority verdict first",
        "p/n, counts only", "p/n, final (ours)", "Oracle (gold known)"]
vals = {"English": [0.2138, 0.2043, 0.2072, 0.2175, np.nan, 0.2463, 0.2522, 0.2552, 0.2822],
        "Arabic": [0.2156, 0.1967, np.nan, np.nan, 0.2473, 0.2748, 0.3220, 0.3419, 0.3426],
        "Spanish": [0.2170, 0.1972, np.nan, np.nan, 0.2161, 0.2762, 0.2834, 0.3155, 0.3224]}
fig, ax = plt.subplots(figsize=(COL, 2.25)); style(ax, "x")
for k, (lg, c, mk) in enumerate([("English", BLUE, "o"), ("Arabic", ORANGE, "s"), ("Spanish", AQUA, "D")]):
    y = np.arange(len(meth))[::-1] + (1 - k) * 0.22
    v = np.array(vals[lg]); ok = ~np.isnan(v)
    ax.scatter(v[ok], y[ok], color=c, marker=mk, s=16, label=lg, zorder=3, edgecolor="white", lw=0.4)
for lg, c, top in [("English", BLUE, 0.2421), ("Arabic", ORANGE, 0.3406), ("Spanish", AQUA, 0.2946)]:
    ax.axvline(top, color=c, lw=0.7, ls=":", alpha=0.9)
ax.set_yticks(np.arange(len(meth))[::-1]); ax.set_yticklabels(meth, fontsize=6.6)
ax.set_xlabel("test Recall@5 (all rows); dotted: leaderboard #1 per language")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.5)
save(fig, "fig_recall.pdf")
