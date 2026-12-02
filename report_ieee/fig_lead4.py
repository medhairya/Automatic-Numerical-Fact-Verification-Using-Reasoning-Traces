"""Lead by m = 4 vs fixed K (vote family, test, dataset order), for slides.

y = share of claims whose verdict equals the 20-trace vote. Writes to report_ieee/figures/:
  fig_lead4_vs_fixedK.png     English, Arabic, Spanish side by side
  fig_lead4_vs_fixedK_en.png  English only, larger
Run: C:/Users/hp/miniconda3/python.exe -I fig_lead4.py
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

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E0D8"
font = "Calibri" if any(f.name == "Calibri" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": font, "font.size": 15, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})

d = pd.read_csv(CSV)
d = d[(d.family == "vote") & (d.setting == "original")]


def panel(ax, lang, show_y, big=False):
    fk = d[(d.language == lang) & (d.method == "fixed K")].sort_values("mean_traces")
    m4 = d[(d.language == lang) & (d.method == "lead m votes") & (d.param == 4)].iloc[0]
    k5 = fk[fk.mean_traces == 5].iloc[0]
    fs = 15 if big else 13
    ax.plot(fk.mean_traces, fk.agree_with_ref * 100, color=BLUE, lw=2, marker="o", ms=5, zorder=2,
            label="Fixed K (read exactly K traces)")
    ax.plot([k5.mean_traces], [k5.agree_with_ref * 100], ls="none", marker="o", ms=11, color=BLUE,
            markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.plot([m4.mean_traces], [m4.agree_with_ref * 100], ls="none", marker="s", ms=13, color=ORANGE,
            markeredgecolor="white", markeredgewidth=2, zorder=4, label="Lead by m = 4 (stop when 4 votes ahead)")
    # labels
    ax.annotate(f"Lead by m=4\n{m4.mean_traces:.1f} traces → {m4.agree_with_ref * 100:.1f}%",
                (m4.mean_traces, m4.agree_with_ref * 100), xytext=(0, 12), textcoords="offset points",
                ha="center", va="bottom", fontsize=fs, color=INK, fontweight="bold")
    ax.annotate(f"Fixed K=5\n5 traces → {k5.agree_with_ref * 100:.1f}%", (5, k5.agree_with_ref * 100),
                xytext=(10, -14), textcoords="offset points", ha="left", va="top", fontsize=fs, color=INK)
    # gap at the same cost
    gap = (m4.agree_with_ref - k5.agree_with_ref) * 100
    ax.annotate("", xy=(m4.mean_traces, m4.agree_with_ref * 100 - 0.35), xytext=(5, k5.agree_with_ref * 100 + 0.35),
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
    mid = (m4.agree_with_ref + k5.agree_with_ref) * 50
    ax.annotate(f"+{gap:.1f} pts", (5, mid), xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
                fontsize=fs, color=MUTED, fontweight="bold")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(89, 103.2)
    ax.set_yticks([90, 92, 94, 96, 98, 100])
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("average traces read per claim")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    if show_y:
        ax.set_ylabel("same verdict as 20 traces (%)")


# three languages
fig, axes = plt.subplots(1, 3, figsize=(13.33, 4.9), sharey=True)
for i, (ax, (lang, label)) in enumerate(zip(axes, [("english", "English"), ("arabic", "Arabic"), ("spanish", "Spanish")])):
    panel(ax, lang, show_y=(i == 0))
    ax.set_title(label, fontsize=17, loc="left", fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(os.path.join(OUT, "fig_lead4_vs_fixedK.png"), dpi=220, facecolor="white")
plt.close(fig)

# English only
fig, ax = plt.subplots(figsize=(10, 5.8))
panel(ax, "english", show_y=True, big=True)
ax.legend(loc="lower right", frameon=False, fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_lead4_vs_fixedK_en.png"), dpi=220, facecolor="white")
plt.close(fig)
print("done")
