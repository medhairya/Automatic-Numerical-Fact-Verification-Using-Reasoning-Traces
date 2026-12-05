"""Figures for the PPT-based report (no v2 naming). Writes to report_ieee/figures/:
  fig_stop_rules.pdf   fixed K (vote) vs lead by m = 4, Beta t = 0.95 and margin q = 0.6, test, dataset order
  fig_mlp_margin.pdf   decision margin of the MLP verifier (English test) for correct vs wrong predictions
Run: C:/Users/hp/miniconda3/python.exe -I fig_report_nov.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "figures")
Q_LIST = [0.2, 0.4, 0.6, 0.8, 0.9]   # order of the margin rows in the CSV (TAU_Q in the stopping script)
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00a884", "#8e5bd6"
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E0D8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "pdf.fonttype": 42})

# ---------------- stopping rules ----------------
d = pd.read_csv(os.path.join(ROOT, "results", "adaptive_stopping_all_languages.csv"))
d = d[d.setting == "original"]
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), sharey=True)
for i, (ax, (lang, label)) in enumerate(zip(axes, [("english", "English"), ("arabic", "Arabic"), ("spanish", "Spanish")])):
    v = d[(d.language == lang) & (d.family == "vote")]
    c = d[(d.language == lang) & (d.family == "classifier")]
    mg = c[c.method == "margin stop"].copy()
    mg["q"] = Q_LIST
    fk = v[v.method == "fixed K"].sort_values("mean_traces")
    ax.plot(fk.mean_traces, fk.agree_with_ref * 100, color=BLUE, lw=1.4, marker="o", ms=2.6, zorder=2,
            label="Fixed $K$ (read exactly $K$ traces)")
    pts = [("Lead by $m=4$", ORANGE, "s", 6.5, v[(v.method == "lead m votes") & (v.param == 4)].iloc[0]),
           ("Beta, $t=0.95$", GREEN, "D", 6.0, v[(v.method.str.startswith("Beta")) & (v.param == 0.95)].iloc[0]),
           ("Margin, $q=0.6$", PURPLE, "^", 7.5, mg[mg.q == 0.6].iloc[0])]
    for name, col, mk, ms, r in pts:
        ax.plot([r.mean_traces], [r.agree_with_ref * 100], ls="none", marker=mk, ms=ms, color=col,
                markeredgecolor="white", markeredgewidth=0.9, alpha=0.95, zorder=5 if mk == "D" else 4, label=name)
    ax.set_title(label, fontsize=9, loc="left", fontweight="bold")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(89, 100.9)
    ax.set_yticks([90, 92, 94, 96, 98, 100])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("average traces read per claim")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    if i == 0:
        ax.set_ylabel("same verdict as 20 traces (%)")
        h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0),
           handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
fig.savefig(os.path.join(OUT, "fig_stop_rules.pdf"))
plt.close(fig)

# ---------------- MLP margin ----------------
m = pd.read_csv(os.path.join(ROOT, "my data", "noattn_dup_1024_test_raw_confidence_scores.csv"))
pr = m[["prob_False", "prob_True", "prob_Conflicting"]].values
s = np.sort(pr, 1)
marg = s[:, -1] - s[:, -2]
ok = (m.true_label == m.predicted_verdict).values
groups = [("Correct", marg[ok], BLUE), ("Wrong", marg[~ok], ORANGE)]
fig, ax = plt.subplots(figsize=(3.4, 2.15))
for j, (name, x, col) in enumerate(groups):
    vp = ax.violinplot([x], positions=[j], widths=0.8, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(col); b.set_alpha(0.22); b.set_edgecolor(col); b.set_linewidth(0.8)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    ax.add_patch(plt.Rectangle((j - 0.09, q1), 0.18, q3 - q1, facecolor=col, edgecolor="white", lw=0.8, zorder=3))
    ax.plot([j - 0.09, j + 0.09], [med, med], color="white", lw=1.6, zorder=4)
    ax.annotate(f"median {med:.2f}", (j + 0.12, med), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=7.5, color=INK, fontweight="bold")
ax.set_xticks([0, 1])
ax.set_xticklabels([f"Correct (n={ok.sum():,})", f"Wrong (n={(~ok).sum():,})"])
ax.set_xlim(-0.6, 1.75)
ax.set_ylim(0, 1)
ax.set_ylabel("margin $\\hat p_{(1)}-\\hat p_{(2)}$")
ax.grid(axis="y", color=GRID, lw=0.7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_mlp_margin.pdf"))
plt.close(fig)
print("done")
