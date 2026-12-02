"""Margin stopping (v2) vs the fixed-K vote line used in the Beta chart (test, dataset order), for slides.

Same layout as fig_beta95.py. Each method is compared with its OWN 20-trace answer:
fixed K (vote) with the 20-trace vote, margin stopping (v2) with v2 at 20 traces.
q = 0.6 is shown in every language (about the same budget as Beta t = 0.95).
Writes to report_ieee/figures/:
  fig_margin_vs_fixedK_vote.png     English, Arabic, Spanish side by side
  fig_margin_vs_fixedK_vote_en.png  English only, larger
Run: C:/Users/hp/miniconda3/python.exe -I fig_margin_vote.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "..", "results", "adaptive_stopping_all_languages.csv")
OUT = os.path.join(HERE, "figures")
Q_LIST = [0.2, 0.4, 0.6, 0.8, 0.9]   # order of the margin rows in the CSV (TAU_Q in the stopping script)
Q_SHOW = 0.6

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E0D8"
font = "Calibri" if any(f.name == "Calibri" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": font, "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

d = pd.read_csv(CSV)
d = d[d.setting == "original"]


def panel(ax, lang, show_y, big=False):
    fk = d[(d.language == lang) & (d.family == "vote") & (d.method == "fixed K")].sort_values("mean_traces")
    mg = d[(d.language == lang) & (d.family == "classifier") & (d.method == "margin stop")].copy()
    mg["q"] = Q_LIST
    pt = mg[mg.q == Q_SHOW].iloc[0]
    k = int(round(pt.mean_traces))
    kr = fk[fk.mean_traces == k].iloc[0]
    fs = 15 if big else 13
    ax.plot(fk.mean_traces, fk.agree_with_ref * 100, color=BLUE, lw=2, marker="o", ms=5, zorder=2,
            label="Fixed K (read exactly K traces)")
    ax.plot([k], [kr.agree_with_ref * 100], ls="none", marker="o", ms=11, color=BLUE,
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.plot([pt.mean_traces], [pt.agree_with_ref * 100], ls="none", marker="D", ms=12, color=ORANGE,
            markeredgecolor="white", markeredgewidth=2, zorder=4,
            label=f"Margin stopping, q = {Q_SHOW} (stop when v2's top-two gap ≥ τ)")
    gap = (pt.agree_with_ref - kr.agree_with_ref) * 100
    small = abs(gap) < 1.5   # too little room for an arrow: put the gap in the label instead
    extra = f"\n({gap:+.1f} pts vs fixed K={k})" if small else ""
    ax.annotate(f"Margin stopping, q={Q_SHOW}\n{pt.mean_traces:.1f} traces → {pt.agree_with_ref * 100:.1f}%{extra}",
                (pt.mean_traces, pt.agree_with_ref * 100), xytext=(-30, 22) if small else (0, 12),
                textcoords="offset points", ha="center", va="bottom", fontsize=fs, color=INK, fontweight="bold")
    ax.annotate(f"Fixed K={k}\n{k} traces → {kr.agree_with_ref * 100:.1f}%", (k, kr.agree_with_ref * 100),
                xytext=(12, -30), textcoords="offset points", ha="left", va="top", fontsize=fs, color=INK)
    if not small:
        ax.annotate("", xy=(pt.mean_traces, pt.agree_with_ref * 100 - 0.35), xytext=(k, kr.agree_with_ref * 100 + 0.35),
                    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
        mid = (pt.agree_with_ref + kr.agree_with_ref) * 50
        ax.annotate(f"{gap:+.1f} pts", (min(k, pt.mean_traces), mid), xytext=(-10, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=fs, color=MUTED, fontweight="bold")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(89, 103.4)
    ax.set_yticks([90, 92, 94, 96, 98, 100])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("average traces read per claim")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    if show_y:
        ax.set_ylabel("same verdict as 20 traces (%)")


NOTE = "Each method is compared with its own 20-trace answer: fixed K with the 20-trace vote, margin stopping with v2 at 20 traces."

fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.1), sharey=True)
for i, (ax, (lang, label)) in enumerate(zip(axes, [("english", "English"), ("arabic", "Arabic"), ("spanish", "Spanish")])):
    panel(ax, lang, show_y=(i == 0))
    ax.set_title(label, fontsize=17, loc="left", fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.02))
fig.text(0.5, 0.01, NOTE, ha="center", va="bottom", fontsize=12, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 0.92))
fig.savefig(os.path.join(OUT, "fig_margin_vs_fixedK_vote.png"), dpi=220, facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6.1))
panel(ax, "english", show_y=True, big=True)
ax.legend(loc="lower right", frameon=False, fontsize=14)
fig.text(0.5, 0.01, NOTE.replace(": ", ":\n", 1), ha="center", va="bottom", fontsize=12, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(OUT, "fig_margin_vs_fixedK_vote_en.png"), dpi=220, facecolor="white")
plt.close(fig)
print("done")
