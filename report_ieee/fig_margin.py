"""Margin stopping vs fixed K, both with the v2 classifier (test, dataset order), for slides.

y = share of claims whose verdict equals v2 reading all 20 traces. All five margin thresholds
(tau = 20/40/60/80/90th percentile of validation margins) are drawn; q = 0.4 is highlighted in every
language and compared with fixed K at the nearest whole number of traces. Writes to report_ieee/figures/:
  fig_margin_vs_fixedK.png     English, Arabic, Spanish side by side
  fig_margin_vs_fixedK_en.png  English only, larger
Run: C:/Users/hp/miniconda3/python.exe -I fig_margin.py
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
Q_SHOW = 0.4

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E0D8"
font = "Calibri" if any(f.name == "Calibri" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": font, "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

d = pd.read_csv(CSV)
d = d[(d.family == "classifier") & (d.setting == "original")]


def panel(ax, lang, title, show_y, big=False):
    fk = d[(d.language == lang) & (d.method == "fixed K")].sort_values("mean_traces")
    mg = d[(d.language == lang) & (d.method == "margin stop")].copy()
    mg["q"] = Q_LIST
    mg = mg.sort_values("mean_traces")
    hi = mg[mg.q == Q_SHOW].iloc[0]
    k = int(round(hi.mean_traces))
    kr = fk[fk.mean_traces == k].iloc[0]
    fs = 15 if big else 13
    ax.plot(fk.mean_traces, fk.agree_with_ref * 100, color=BLUE, lw=2, marker="o", ms=5, zorder=2,
            label="Fixed K with v2 (read exactly K traces)")
    ax.plot(mg.mean_traces, mg.agree_with_ref * 100, color=ORANGE, lw=2, ls="--", marker="s", ms=8,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3,
            label="Margin stopping (stop when v2's top-two gap ≥ τ)")
    ax.plot([k], [kr.agree_with_ref * 100], ls="none", marker="o", ms=11, color=BLUE,
            markeredgecolor="white", markeredgewidth=2, zorder=4)
    ax.plot([hi.mean_traces], [hi.agree_with_ref * 100], ls="none", marker="D", ms=13, color=ORANGE,
            markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.annotate(f"q={Q_SHOW}", (hi.mean_traces, hi.agree_with_ref * 100), xytext=(-9, 8), textcoords="offset points",
                ha="right", va="bottom", fontsize=fs, color=INK, fontweight="bold")
    gap = (hi.agree_with_ref - kr.agree_with_ref) * 100
    sub = (f"Margin q={Q_SHOW}: {hi.mean_traces:.1f} traces → {hi.agree_with_ref * 100:.1f}%\n"
           f"Fixed K={k}: {k} traces → {kr.agree_with_ref * 100:.1f}%   (+{gap:.1f} pts)")
    ax.set_title(title, fontsize=19 if big else 17, loc="left", fontweight="bold", pad=52 if big else 46)
    ax.text(0, 1.02, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=fs - 1, color=MUTED, linespacing=1.3)
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(86, 101.8)
    ax.set_yticks([86, 88, 90, 92, 94, 96, 98, 100])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("average traces read per claim")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    if show_y:
        ax.set_ylabel("same verdict as v2 with 20 traces (%)")


fig, axes = plt.subplots(1, 3, figsize=(13.33, 5.3), sharey=True)
for i, (ax, (lang, label)) in enumerate(zip(axes, [("english", "English"), ("arabic", "Arabic"), ("spanish", "Spanish")])):
    panel(ax, lang, label, show_y=(i == 0))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.01))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(OUT, "fig_margin_vs_fixedK.png"), dpi=220, facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 6.2))
panel(ax, "english", "English", show_y=True, big=True)
ax.legend(loc="lower right", frameon=False, fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_margin_vs_fixedK_en.png"), dpi=220, facecolor="white")
plt.close(fig)
print("done")
