"""Original diagrams for the short course (pipeline + waterfall). Run before build_course.py."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

BLUE, ORANGE, GREY, GREEN = "#1f6fb2", "#d9661f", "#666666", "#2e8b57"


def box(ax, x, y, w, h, text, fc, ec, fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            weight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=0, shrinkB=0))


def pipeline():
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.7); ax.axis("off")
    # Row labels
    ax.text(0.05, 4.45, "STAGE 1: learn in Madrid (76,000 labelled squares)", fontsize=10,
            weight="bold", color=BLUE)
    ax.text(0.05, 2.15, "STAGE 2: adapt to Amsterdam (5 to 200 labels per class)", fontsize=10,
            weight="bold", color=ORANGE)
    lb, lo = "#e6f0fa", "#fdeee3"
    # Stage 1 row
    box(ax, 0.05, 2.75, 2.0, 1.35, "Landsat record\n40 years x 6 bands\nper 30 m square", "#f2f2f2", GREY)
    box(ax, 2.45, 2.75, 2.25, 1.35, "(1) City-relative\nfeatures (448)\n+ (2) Presto\nembeddings (640)", lb, BLUE)
    box(ax, 5.1, 2.75, 2.0, 1.35, "(3) LightGBM\nMadrid model\n(boosted trees)", lb, BLUE, bold=True)
    box(ax, 7.5, 2.75, 2.4, 1.35, "Probabilities for\n4 age classes\n(the 'first guess')", lb, BLUE)
    arrow(ax, 2.05, 3.42, 2.45, 3.42); arrow(ax, 4.7, 3.42, 5.1, 3.42); arrow(ax, 7.1, 3.42, 7.5, 3.42)
    # Stage 2 row
    box(ax, 0.05, 0.25, 2.1, 1.5, "Amsterdam squares\n(same features)\n+ a few labels", "#f2f2f2", GREY)
    box(ax, 2.55, 0.25, 2.3, 1.5, "(4) Correction:\nlogistic regression on\nfirst guess + 40 PCA\ncomponents", lo, ORANGE)
    box(ax, 5.25, 0.25, 2.2, 1.5, "(5) Self-training\non confident\nunlabelled squares\n(6) peak rule, n>=50", lo, ORANGE)
    box(ax, 7.85, 0.25, 2.05, 1.5, "Final age class\nfor every\nAmsterdam square", "#e8f5ec", GREEN, bold=True)
    arrow(ax, 2.15, 1.0, 2.55, 1.0); arrow(ax, 4.85, 1.0, 5.25, 1.0); arrow(ax, 7.45, 1.0, 7.85, 1.0)
    # first guess feeds the correction
    ax.annotate("", xy=(4.4, 1.75), xytext=(8.0, 2.75),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, ls="--"))
    ax.text(6.75, 2.22, "Madrid's first guess is passed on", fontsize=8.5, color=BLUE, style="italic")
    ax.text(0.1, 0.02, "(7) optional: choose WHICH Amsterdam squares to label (k-means 'representative' picks)",
            fontsize=8.5, color=GREY, style="italic")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(HERE, "fig_pipeline.png"), dpi=220)
    plt.close(fig)


def waterfall():
    steps = ["Organiser\nbaseline", "Features +\nfirst guess\n+ correction", "+ Self-\ntraining",
             "+ Presto", "+ Peak rule\n(n>=50)", "+ Smart\nlabels"]
    vals = [0.593, 0.645, 0.659, 0.667, 0.677, 0.688]
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    prev = None
    for i, v in enumerate(vals):
        if i == 0:
            ax.bar(i, v - 0.55, bottom=0.55, color="#9a9a9a", width=0.62)
        else:
            ax.bar(i, v - prev, bottom=prev, color=ORANGE if i == 5 else BLUE, width=0.62)
            ax.plot([i - 1 + 0.31, i - 0.31], [prev, prev], color="#999999", lw=0.8, ls=":")
        ax.text(i, v + 0.003, f"{v:.3f}" if i in (0, 4, 5) else f"~{v:.3f}", ha="center",
                va="bottom", fontsize=9)
        prev = v
    ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps, fontsize=8.6)
    ax.set_ylim(0.55, 0.705)
    ax.set_ylabel("Average Amsterdam\nmacro F1", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "fig_waterfall.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    pipeline()
    waterfall()
