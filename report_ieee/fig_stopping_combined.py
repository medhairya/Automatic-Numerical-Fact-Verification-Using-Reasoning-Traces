"""Final stopping-rule summary for slides: fixed K vs lead by m = 4, Beta t = 0.95 and margin q = 0.6.

One panel per language (test, dataset order). y = share of claims with the same verdict as the rule's own
20-trace answer (vote rules: 20-trace vote; margin stopping: v2 at 20 traces). Under each panel a small
table gives traces read, agreement, and fixed K at the nearest whole number of traces.
Writes report_ieee/figures/fig_stopping_combined.png
Run: C:/Users/hp/miniconda3/python.exe -I fig_stopping_combined.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results", "adaptive_stopping_all_languages.csv")
OUT = os.path.join(HERE, "figures", "fig_stopping_combined.png")
Q_LIST = [0.2, 0.4, 0.6, 0.8, 0.9]   # order of the margin rows in the CSV (TAU_Q in the stopping script)

BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00a884", "#8e5bd6"
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E0D8"
font = "Calibri" if any(f.name == "Calibri" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": font, "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

d = pd.read_csv(CSV)
d = d[d.setting == "original"]


def rules(lang):
    v = d[(d.language == lang) & (d.family == "vote")]
    c = d[(d.language == lang) & (d.family == "classifier")]
    mg = c[c.method == "margin stop"].copy()
    mg["q"] = Q_LIST
    return [
        ("Lead by m = 4", ORANGE, "s", v[(v.method == "lead m votes") & (v.param == 4)].iloc[0]),
        ("Beta, t = 0.95", GREEN, "D", v[(v.method.str.startswith("Beta")) & (v.param == 0.95)].iloc[0]),
        ("Margin, q = 0.6", PURPLE, "^", mg[mg.q == 0.6].iloc[0]),
    ]


LANGS = [("english", "English"), ("arabic", "Arabic"), ("spanish", "Spanish")]
fig = plt.figure(figsize=(13.33, 7.0))
gs = fig.add_gridspec(2, 3, height_ratios=[3.1, 1.15], hspace=0.42, wspace=0.12,
                      left=0.065, right=0.985, top=0.86, bottom=0.07)
for i, (lang, label) in enumerate(LANGS):
    ax = fig.add_subplot(gs[0, i], sharey=None)
    fk = d[(d.language == lang) & (d.family == "vote") & (d.method == "fixed K")].sort_values("mean_traces")
    ax.plot(fk.mean_traces, fk.agree_with_ref * 100, color=BLUE, lw=2, marker="o", ms=5, zorder=2,
            label="Fixed K (read exactly K traces)")
    rs = rules(lang)
    for name, col, mk, r in rs:
        ax.plot([r.mean_traces], [r.agree_with_ref * 100], ls="none", marker=mk, ms=13 if mk != "^" else 14,
                color=col, markeredgecolor="white", markeredgewidth=1.8, alpha=0.95, zorder=4, label=name)
    ax.set_title(label, fontsize=17, loc="left", fontweight="bold")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(89, 101)
    ax.set_yticks([90, 92, 94, 96, 98, 100])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("average traces read per claim")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    if i == 0:
        ax.set_ylabel("same verdict as 20 traces (%)")
        handles, labels = ax.get_legend_handles_labels()
    else:
        ax.set_yticklabels([])
    # table under the panel
    tx = fig.add_subplot(gs[1, i])
    tx.axis("off")
    tx.set_xlim(0, 1)
    tx.set_ylim(0, 1)
    cols = [0.07, 0.47, 0.63, 0.83]
    for x, h in zip(cols, ["Rule", "Traces", "Same", "Fixed K"]):
        tx.text(x, 0.92, h, fontsize=12.5, color=MUTED, fontweight="bold", va="center")
    for j, (name, col, mk, r) in enumerate(rs):
        y = 0.68 - j * 0.25
        k = int(round(r.mean_traces))
        kr = fk[fk.mean_traces == k].iloc[0]
        tx.plot([0.025], [y], marker=mk, ms=10, color=col, markeredgecolor="white", markeredgewidth=1.2, ls="none")
        tx.text(cols[0], y, name, fontsize=12.5, color=INK, va="center")
        tx.text(cols[1], y, f"{r.mean_traces:.1f}", fontsize=12.5, color=INK, va="center")
        tx.text(cols[2], y, f"{r.agree_with_ref * 100:.1f}%", fontsize=12.5, color=INK, va="center", fontweight="bold")
        tx.text(cols[3], y, f"K={k}: {kr.agree_with_ref * 100:.1f}%", fontsize=12.5, color=MUTED, va="center")

fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=13.5, bbox_to_anchor=(0.5, 0.995),
           handletextpad=0.4, columnspacing=1.4)
fig.text(0.5, 0.008, "Each rule is compared with its own 20-trace answer: fixed K, lead by m and Beta with the 20-trace vote; "
         "margin stopping with v2 at 20 traces. \"Fixed K\" column: fixed K at the same budget.",
         ha="center", va="bottom", fontsize=11.5, color=MUTED)
fig.savefig(OUT, dpi=220, facecolor="white")
print("wrote", OUT)
