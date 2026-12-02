"""Render the nephoscan system-architecture diagram as a PNG for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


BOX_COLOR = "#F7F0E3"
EDGE_COLOR = "#1E2D3B"
ACCENT = "#C5A059"


def _box(ax, xy, w, h, text, color=BOX_COLOR, edge=EDGE_COLOR, bold=False):
    rect = patches.FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        linewidth=1.4, edgecolor=edge, facecolor=color,
    )
    ax.add_patch(rect)
    ax.text(
        xy[0] + w / 2, xy[1] + h / 2, text,
        ha="center", va="center",
        fontsize=10, color=EDGE_COLOR,
        fontweight="bold" if bold else "normal",
        wrap=True,
    )


def _arrow(ax, a, b, label=None):
    ax.annotate(
        "", xy=b, xytext=a,
        arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.6, mutation_scale=14),
    )
    if label:
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        ax.text(mx, my + 0.08, label, fontsize=8, color=EDGE_COLOR, ha="center")


def main(out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")

    _box(ax, (0.3, 6.0), 2.6, 1.3, "OSV advisories\n(PyPI / npm)\nfix commits", bold=True)
    _box(ax, (3.3, 6.0), 2.6, 1.3, "Repository cloner\n(bare clones)")
    _box(ax, (6.3, 6.0), 2.6, 1.3, "SZZ blame\nlabel positives,\ndedupe")
    _box(ax, (9.3, 6.0), 3.3, 1.3, "Labeled corpus\n(JSONL: diff,\nlabel, repo, time)", bold=True)

    _arrow(ax, (2.9, 6.65), (3.3, 6.65))
    _arrow(ax, (5.9, 6.65), (6.3, 6.65))
    _arrow(ax, (8.9, 6.65), (9.3, 6.65))

    _box(ax, (0.3, 3.8), 2.8, 1.6, "Time-matched\nsampling (1:5\nwithin 90 days)\nrepo-disjoint split")
    _box(ax, (3.5, 3.8), 3.0, 1.6, "Feature extractor\ndense (24 feats) +\nTF-IDF(code tokens)\nstandardise")
    _box(ax, (6.8, 3.8), 5.8, 1.6,
         "Model zoo (trained independently)\n"
         "Logistic Regression  .  Grad.-Boosted Trees  .  Random Forest\n"
         "Linear SVM  .  k-NN  .  MLP  .  LR+GBM ensemble", bold=True, color="#FFFFFF")

    _arrow(ax, (10.95, 6.0), (10.95, 5.4))
    _arrow(ax, (3.1, 4.6), (3.5, 4.6))
    _arrow(ax, (6.5, 4.6), (6.8, 4.6))

    _box(ax, (0.3, 1.6), 3.4, 1.6,
         "Baselines\nage (no code)  .  churn\nkeyword count")
    _box(ax, (4.0, 1.6), 4.3, 1.6,
         "Evaluation\nROC-AUC  .  PR-AUC\nPrecision / Recall / F1\nConfusion matrix\nBootstrap 95% CI")
    _box(ax, (8.6, 1.6), 4.0, 1.6,
         "Conformal abstention\n(class-conditional,\nMondrian)\nhigh / uncertain / low", color="#FFFFFF")

    _arrow(ax, (5.3, 3.8), (5.3, 3.2))
    _arrow(ax, (8.3, 3.8), (8.3, 3.2))
    _arrow(ax, (10.6, 3.8), (10.6, 3.2))
    _arrow(ax, (2.0, 3.8), (2.0, 3.2))

    _box(ax, (0.3, 0.1), 5.8, 1.1,
         "nephoscan risk score <range>\nranked commits  high / uncertain / low  +  explanations", bold=True)
    _box(ax, (6.5, 0.1), 6.1, 1.1,
         "nephoscan public-env <repo> --bundle <build>\nenv prefix + bundle cross-check exposure report", bold=True)

    _arrow(ax, (3.0, 1.6), (3.0, 1.2))
    _arrow(ax, (10.0, 1.6), (10.0, 1.2))

    fig.suptitle("Nephoscan system architecture", fontsize=13, color=EDGE_COLOR, y=0.98, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    return out


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "report" / "figures" / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    main(out)
    print(f"wrote {out}")
