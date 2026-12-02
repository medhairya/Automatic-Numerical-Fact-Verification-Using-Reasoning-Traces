"""Lead-by-m vs fixed-K stopping (vote family, test, dataset order), for slides.

Writes two PNGs to report_ieee/figures/:
  fig_lead_vs_fixedK_agreement.png  share of claims with the same verdict as the 20-trace vote
  fig_lead_vs_fixedK_f1.png         test Macro-F1, with the 20-trace vote as a dashed reference
Run: C:/Users/hp/miniconda3/python.exe -I fig_lead_fixed.py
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
LANGS = [("english", "English"), ("arabic", "Arabic"), ("spanish", "Spanish")]


def panel(ax, lang, metric, show_y):
    fk = d[(d.language == lang) & (d.method == "fixed K")].sort_values("mean_traces")
    lm = d[(d.language == lang) & (d.method == "lead m votes")].sort_values("param")
    scale = 100 if metric == "agree_with_ref" else 1
    ax.plot(fk.mean_traces, fk[metric] * scale, color=BLUE, lw=2, marker="o", ms=5, zorder=2, label="Fixed K (read exactly K traces)")
    ax.plot(lm.mean_traces, lm[metric] * scale, color=ORANGE, lw=2, ls="--", marker="s", ms=10,
            markeredgecolor="white", markeredgewidth=2, zorder=3, label="Lead by m (stop when m votes ahead)")
    offsets = {2: (-7, 5, "right"), 3: (-7, 5, "right"), 4: (8, -17, "left"), 5: (9, -3, "left")}
    for _, r in lm.iterrows():
        dx, dy, ha = offsets[int(r.param)]
        ax.annotate(f"m={int(r.param)}", (r.mean_traces, r[metric] * scale), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, fontsize=13, color=INK, fontweight="bold")
    if metric == "agree_with_ref":
        rows = [f"m={int(r.param)}:  {r.mean_traces:.1f} traces → {r[metric] * 100:.1f}%" for _, r in lm.iterrows()]
        k5 = fk[fk.mean_traces == 5][metric].iloc[0] * 100
        txt = "Lead by m\n" + "\n".join(rows) + f"\n\nFixed K=5:  5 traces → {k5:.1f}%"
        ax.text(0.97, 0.04, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=12, color=INK,
                linespacing=1.35, bbox=dict(boxstyle="round,pad=0.5", fc="#F7F5F0", ec=GRID))
    if metric == "macro_f1":
        ref = fk[fk.mean_traces == 20][metric].iloc[0]
        ax.axhline(ref, color=MUTED, lw=1.2, ls=":", zorder=1)
        ax.annotate("20-trace vote", (20, ref), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=12, color=MUTED)
    ax.set_xlim(0.5, 20.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("average traces read per claim")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    if show_y:
        ax.set_ylabel("same verdict as 20 traces (%)" if metric == "agree_with_ref" else "test Macro-F1")


for metric, name, title in [("agree_with_ref", "fig_lead_vs_fixedK_agreement.png", None),
                            ("macro_f1", "fig_lead_vs_fixedK_f1.png", None)]:
    fig, axes = plt.subplots(1, 3, figsize=(13.33, 4.9), sharey=(metric == "agree_with_ref"))
    for i, (ax, (lang, label)) in enumerate(zip(axes, LANGS)):
        panel(ax, lang, metric, show_y=(i == 0))
        ax.set_title(label, fontsize=17, loc="left", fontweight="bold")
    if metric == "agree_with_ref":
        axes[0].set_ylim(top=101.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=14, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(OUT, name), dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))
