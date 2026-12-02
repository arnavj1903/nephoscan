"""Report-quality matplotlib plots from a ComparisonResult.

Saves ROC curves, Precision-Recall curves, confusion-matrix heatmaps per model,
a feature-importance bar chart and a summary bar comparison of the headline
metrics. All plots use matplotlib only (no seaborn) so the report builds on any
machine that already has the training dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare import ComparisonResult, CVResult, ModelMetrics

_LEARNED = {"logreg", "gbm", "random_forest", "linear_svm", "knn", "mlp", "ensemble_lr_gbm"}


def _learned(result: ComparisonResult) -> List[ModelMetrics]:
    return [m for m in result.models if m.name in _LEARNED]


def _baselines(result: ComparisonResult) -> List[ModelMetrics]:
    return [m for m in result.models if m.name.startswith("baseline_")]


def plot_roc(result: ComparisonResult, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for m in _learned(result):
        ax.plot(m.fpr, m.tpr, label=f"{m.name} (AUC={m.roc_auc:.3f})", linewidth=1.8)
    for m in _baselines(result):
        ax.plot(m.fpr, m.tpr, label=f"{m.name} (AUC={m.roc_auc:.3f})", linestyle="--", linewidth=1.3, alpha=0.75)
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves: held-out repositories")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_pr(result: ComparisonResult, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for m in _learned(result):
        ax.plot(m.recall_curve, m.precision_curve, label=f"{m.name} (AP={m.pr_auc:.3f})", linewidth=1.8)
    for m in _baselines(result):
        ax.plot(
            m.recall_curve,
            m.precision_curve,
            label=f"{m.name} (AP={m.pr_auc:.3f})",
            linestyle="--",
            linewidth=1.3,
            alpha=0.75,
        )
    base = result.positive_rate_test
    ax.axhline(base, color="gray", linestyle=":", linewidth=1, label=f"chance ({base:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall: held-out repositories")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_metric_bars(result: ComparisonResult, out: Path) -> Path:
    models = sorted(result.models, key=lambda m: -m.pr_auc)
    names = [m.name for m in models]
    cols = {
        "ROC-AUC": [m.roc_auc for m in models],
        "PR-AUC": [m.pr_auc for m in models],
        "F1": [m.f1 for m in models],
        "Recall": [m.recall for m in models],
    }
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for i, (label, values) in enumerate(cols.items()):
        ax.bar(x + (i - 1.5) * width, values, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on held-out repositories")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_confusions(result: ComparisonResult, out: Path, top: int = 4) -> Path:
    learned = sorted(_learned(result), key=lambda m: -m.pr_auc)[:top]
    n = len(learned)
    if n == 0:
        return out
    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes_flat = np.array(axes).reshape(-1) if n > 1 else np.array([axes])
    for ax, m in zip(axes_flat, learned):
        cm = np.array(m.confusion)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{m.name}\n(threshold={m.threshold:.2f}, F1={m.f1:.2f})", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred clean", "pred vuln"])
        ax.set_yticklabels(["true clean", "true vuln"])
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices at F1-optimal threshold", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_feature_importance(result: ComparisonResult, out: Path, top_n: int = 15) -> Path:
    if not result.feature_importance:
        return out
    items = sorted(result.feature_importance.items(), key=lambda kv: -kv[1])[:top_n]
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh(names, vals, color="#2a6edb")
    ax.set_xlabel("|coefficient| in logistic regression")
    ax.set_title("Top learned features (logreg on standardised inputs)")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_cv_bars(result: CVResult, out: Path) -> Path:
    """Per-model metric bars with 95% bootstrap CI error bars from grouped CV."""
    if not result.models:
        return out
    names = [m.name for m in result.models]
    keys = ("roc_auc", "pr_auc", "f1", "recall")
    labels = ("ROC-AUC", "PR-AUC", "F1", "Recall")
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    colours = ("#2a6edb", "#e8893c", "#36a53a", "#c43232")
    for i, (k, label, c) in enumerate(zip(keys, labels, colours)):
        values = [m.means[k] for m in result.models]
        lower = [max(0.0, m.means[k] - m.lo[k]) for m in result.models]
        upper = [max(0.0, m.hi[k] - m.means[k]) for m in result.models]
        ax.bar(x + (i - 1.5) * width, values, width, label=label, color=c,
               yerr=[lower, upper], capsize=3, ecolor="#404040")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Grouped {result.n_folds}-fold CV over repositories "
        f"(95% cluster-bootstrap CIs; {result.n_samples} matched commits)"
    )
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_all(result: ComparisonResult, directory: Path) -> Dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    return {
        "roc": plot_roc(result, directory / "roc_curves.png"),
        "pr": plot_pr(result, directory / "pr_curves.png"),
        "bars": plot_metric_bars(result, directory / "metric_bars.png"),
        "confusion": plot_confusions(result, directory / "confusion_matrices.png"),
        "features": plot_feature_importance(result, directory / "feature_importance.png"),
    }
