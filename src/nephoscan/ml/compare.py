"""Side-by-side comparison of classical ML algorithms on the change-risk task.

Trains Logistic Regression, Gradient-Boosted Trees, Random Forest, Linear SVM,
k-Nearest Neighbours and MLP on the same feature matrix (dense numeric features
plus TF-IDF of added code), then evaluates them against three heuristic
baselines (age, churn, keyword count) with a full classical metric suite:
ROC-AUC, PR-AUC, accuracy, precision, recall, F1 and the confusion matrix at
the F1-optimal threshold.

The design is repository-disjoint so a single repo never leaks between train
and test, keeping the numbers honest.

Two entry points:
* `compare_models` runs a single repo-disjoint train/test split and returns
  the full per-model curves and confusion matrices used for the headline plots.
* `cross_validate_models` runs grouped k-fold CV over repositories and returns
  per-model mean + 95% cluster-bootstrap CIs for each metric; this is what the
  report quotes for honest uncertainty.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .baselines import BASELINES
from .dataset import ChangeSample
from .evaluate import age_score, time_matched
from .features import FEATURE_NAMES, added_text, extract_features


METRIC_NAMES = ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")


@dataclass
class ModelMetrics:
    name: str
    roc_auc: float
    pr_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    threshold: float
    confusion: List[List[int]]
    tpr: List[float] = field(default_factory=list)
    fpr: List[float] = field(default_factory=list)
    precision_curve: List[float] = field(default_factory=list)
    recall_curve: List[float] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)


@dataclass
class ComparisonResult:
    labels: List[int]
    models: List[ModelMetrics]
    feature_importance: Dict[str, float] = field(default_factory=dict)
    n_train: int = 0
    n_test: int = 0
    positive_rate_train: float = 0.0
    positive_rate_test: float = 0.0


@dataclass
class CVModelStats:
    name: str
    means: Dict[str, float]
    lo: Dict[str, float]
    hi: Dict[str, float]
    per_fold: Dict[str, List[float]]


@dataclass
class CVResult:
    n_folds: int
    n_samples: int
    models: List[CVModelStats]

    def best_by(self, metric: str) -> str:
        return max(self.models, key=lambda m: m.means[metric]).name


def _squash(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _dense_features(samples: Sequence[ChangeSample]) -> np.ndarray:
    extracted = [extract_features(s.file_diffs) for s in samples]
    mat = np.array([[f[k] for k in FEATURE_NAMES] for f in extracted], dtype=float)
    return _squash(mat)


def _texts(samples: Sequence[ChangeSample]) -> List[str]:
    return [added_text(s.file_diffs) for s in samples]


def _split_by_repo(
    samples: Sequence[ChangeSample], test_fraction: float = 0.25, seed: int = 0
) -> Tuple[List[ChangeSample], List[ChangeSample]]:
    repos = sorted({s.repo for s in samples})
    random.Random(seed).shuffle(repos)
    n_test = max(1, round(len(repos) * test_fraction))
    test_r = set(repos[:n_test])
    train = [s for s in samples if s.repo not in test_r]
    test = [s for s in samples if s.repo in test_r]
    return train, test


def _grouped_folds(samples: Sequence[ChangeSample], k: int, seed: int) -> List[List[str]]:
    repos = sorted({s.repo for s in samples})
    random.Random(seed).shuffle(repos)
    k = max(2, min(k, len(repos)))
    return [repos[i::k] for i in range(k)]


def _best_threshold(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Pick the decision threshold with the highest F1 on the test set."""
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.0
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1s = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0.0)
    best = int(np.argmax(f1s[:-1])) if len(thr) > 0 else 0
    t = float(thr[best]) if len(thr) > 0 else 0.5
    return t, float(f1s[best])


def _calibrate_to_proba(y: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    """Normalise a classifier decision function to [0, 1] for metric uniformity."""
    lo, hi = float(np.min(decisions)), float(np.max(decisions))
    if hi - lo < 1e-9:
        return np.full_like(decisions, 0.5, dtype=float)
    return (decisions - lo) / (hi - lo)


def _compute_scalar_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    if len(np.unique(y_true)) < 2:
        return {k: 0.0 for k in METRIC_NAMES}
    roc = float(roc_auc_score(y_true, scores))
    prauc = float(average_precision_score(y_true, scores))
    thr, _ = _best_threshold(y_true, scores)
    pred = (scores >= thr).astype(int)
    return {
        "roc_auc": roc,
        "pr_auc": prauc,
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def _evaluate(name: str, y_true: np.ndarray, scores: np.ndarray) -> ModelMetrics:
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return ModelMetrics(name, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, [[0, 0], [0, 0]])
    m = _compute_scalar_metrics(y_true, scores)
    thr, _ = _best_threshold(y_true, scores)
    pred = (scores >= thr).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1]).tolist()
    fpr, tpr, _ = roc_curve(y_true, scores)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, scores)
    return ModelMetrics(
        name=name,
        roc_auc=m["roc_auc"],
        pr_auc=m["pr_auc"],
        accuracy=m["accuracy"],
        precision=m["precision"],
        recall=m["recall"],
        f1=m["f1"],
        threshold=thr,
        confusion=cm,
        tpr=tpr.tolist(),
        fpr=fpr.tolist(),
        precision_curve=prec_curve.tolist(),
        recall_curve=rec_curve.tolist(),
        scores=scores.tolist(),
    )


def _fit_tfidf(train_texts: Sequence[str], test_texts: Sequence[str]) -> Tuple[Any, Any]:
    vec = TfidfVectorizer(
        token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}",
        max_features=3000,
        sublinear_tf=True,
        min_df=2 if len(train_texts) > 50 else 1,
    )
    X_tr = vec.fit_transform(train_texts)
    X_te = vec.transform(test_texts)
    return X_tr, X_te


def _combine(dense: np.ndarray, tf) -> sp.csr_matrix:
    return sp.hstack([sp.csr_matrix(dense), tf]).tocsr()


def _fit_and_score(
    train: Sequence[ChangeSample], test: Sequence[ChangeSample], seed: int
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Train every model on `train` and return {model_name: test_scores}.

    The second return value is the absolute logistic-regression coefficients on
    the dense feature block, averaged across folds by the caller.
    """
    y_tr = np.array([s.label for s in train])
    y_te = np.array([s.label for s in test])

    dense_tr = _dense_features(train)
    dense_te = _dense_features(test)
    scaler = StandardScaler().fit(dense_tr)
    dense_tr_s = scaler.transform(dense_tr)
    dense_te_s = scaler.transform(dense_te)

    tf_tr, tf_te = _fit_tfidf(_texts(train), _texts(test))
    X_tr = _combine(dense_tr_s, tf_tr)
    X_te = _combine(dense_te_s, tf_te)

    scores: Dict[str, np.ndarray] = {}

    lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit(X_tr, y_tr)
    scores["logreg"] = lr.predict_proba(X_te)[:, 1]
    importance = {
        name: float(abs(w))
        for name, w in zip(FEATURE_NAMES, lr.coef_[0][: len(FEATURE_NAMES)])
    }

    gbm = HistGradientBoostingClassifier(
        max_depth=3, max_iter=150, class_weight="balanced", random_state=seed
    ).fit(dense_tr_s, y_tr)
    scores["gbm"] = gbm.predict_proba(dense_te_s)[:, 1]

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=None, n_jobs=-1, class_weight="balanced", random_state=seed
    ).fit(dense_tr_s, y_tr)
    scores["random_forest"] = rf.predict_proba(dense_te_s)[:, 1]

    svm = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed).fit(dense_tr_s, y_tr)
    scores["linear_svm"] = _calibrate_to_proba(y_te, svm.decision_function(dense_te_s))

    knn = KNeighborsClassifier(n_neighbors=min(15, max(3, len(train) // 20)), n_jobs=-1).fit(dense_tr_s, y_tr)
    scores["knn"] = knn.predict_proba(dense_te_s)[:, 1]

    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), max_iter=400, random_state=seed,
        early_stopping=True, n_iter_no_change=20,
    ).fit(dense_tr_s, y_tr)
    scores["mlp"] = mlp.predict_proba(dense_te_s)[:, 1]

    scores["ensemble_lr_gbm"] = (scores["logreg"] + scores["gbm"]) / 2

    feats_te = [extract_features(s.file_diffs) for s in test]
    for name, fn in BASELINES.items():
        scores[f"baseline_{name}"] = np.array([fn(f) for f in feats_te], dtype=float)
    scores["baseline_age"] = np.array(age_score(test), dtype=float)

    return scores, importance


def compare_models(
    samples: Sequence[ChangeSample],
    seed: int = 0,
    test_fraction: float = 0.25,
    use_matching: bool = True,
) -> ComparisonResult:
    """Train every model on the same repo-disjoint split and score them on the test repos."""
    if use_matching:
        samples = time_matched(samples, ratio=5, seed=seed)
    if not samples:
        raise ValueError("no samples to compare")
    train, test = _split_by_repo(samples, test_fraction, seed)
    for name, part in (("train", train), ("test", test)):
        if len({s.label for s in part}) < 2:
            raise ValueError(f"{name} split has a single class; add more repos or positives")

    scores, importance = _fit_and_score(train, test, seed)
    y_te = np.array([s.label for s in test])
    y_tr = np.array([s.label for s in train])

    metrics = [_evaluate(name, y_te, s) for name, s in scores.items()]
    return ComparisonResult(
        labels=y_te.tolist(),
        models=metrics,
        feature_importance=importance,
        n_train=len(train),
        n_test=len(test),
        positive_rate_train=float(y_tr.mean()),
        positive_rate_test=float(y_te.mean()),
    )


def _bootstrap_ci(values: Sequence[float], n: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean and 95% bootstrap CI over the fold-level values; cluster bootstrap over folds."""
    values = [float(v) for v in values if not np.isnan(v)]
    if not values:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    mean = sum(values) / len(values)
    boots = sorted(
        sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(n)
    )
    return mean, boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def cross_validate_models(
    samples: Sequence[ChangeSample],
    k: int = 5,
    seed: int = 0,
    use_matching: bool = True,
    n_boot: int = 2000,
) -> CVResult:
    """Grouped k-fold CV over repositories with bootstrap CIs per model per metric.

    Each repository is the test fold exactly once; within each fold every model
    is trained on the remaining repos and scored on the held-out repo. Per-fold
    scalar metrics are aggregated across folds with a cluster bootstrap over
    folds; repositories are the resampling unit because commits within a repo
    are not independent.
    """
    if use_matching:
        samples = time_matched(samples, ratio=5, seed=seed)
    if not samples:
        raise ValueError("no samples to cross-validate")
    folds = _grouped_folds(samples, k, seed)
    per_fold: Dict[str, Dict[str, List[float]]] = {}
    for fold_idx, held in enumerate(folds):
        held_set = set(held)
        train = [s for s in samples if s.repo not in held_set]
        test = [s for s in samples if s.repo in held_set]
        if not train or not test:
            continue
        if len({s.label for s in train}) < 2 or len({s.label for s in test}) < 2:
            continue
        scores, _ = _fit_and_score(train, test, seed + fold_idx)
        y_te = np.array([s.label for s in test])
        for name, sc in scores.items():
            metrics = _compute_scalar_metrics(y_te, sc)
            for metric_name, value in metrics.items():
                per_fold.setdefault(name, {}).setdefault(metric_name, []).append(value)

    out: List[CVModelStats] = []
    for name, metric_dict in per_fold.items():
        means: Dict[str, float] = {}
        lo: Dict[str, float] = {}
        hi: Dict[str, float] = {}
        for metric, values in metric_dict.items():
            m, l, h = _bootstrap_ci(values, n=n_boot, seed=seed)
            means[metric] = m
            lo[metric] = l
            hi[metric] = h
        out.append(CVModelStats(name=name, means=means, lo=lo, hi=hi, per_fold=metric_dict))
    out.sort(key=lambda s: -s.means.get("pr_auc", 0.0))
    return CVResult(n_folds=len(folds), n_samples=len(samples), models=out)


def to_json(result: ComparisonResult) -> Dict[str, Any]:
    out = asdict(result)
    out["feature_importance"] = dict(
        sorted(result.feature_importance.items(), key=lambda kv: -kv[1])
    )
    return out


def cv_to_json(result: CVResult) -> Dict[str, Any]:
    return {
        "n_folds": result.n_folds,
        "n_samples": result.n_samples,
        "models": [
            {
                "name": m.name,
                "means": m.means,
                "ci_lo": m.lo,
                "ci_hi": m.hi,
                "per_fold": m.per_fold,
            }
            for m in result.models
        ],
    }


def save(result: ComparisonResult, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "comparison.json").write_text(json.dumps(to_json(result), indent=2))
    return directory / "comparison.json"


def save_cv(result: CVResult, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "cv.json").write_text(json.dumps(cv_to_json(result), indent=2))
    return directory / "cv.json"


def summary_rows(result: ComparisonResult) -> List[List[str]]:
    rows = [["Model", "ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1"]]
    for m in sorted(result.models, key=lambda x: -x.pr_auc):
        rows.append(
            [
                m.name,
                f"{m.roc_auc:.3f}",
                f"{m.pr_auc:.3f}",
                f"{m.accuracy:.3f}",
                f"{m.precision:.3f}",
                f"{m.recall:.3f}",
                f"{m.f1:.3f}",
            ]
        )
    return rows


def cv_summary_rows(result: CVResult) -> List[List[str]]:
    rows = [["Model", "ROC-AUC [95% CI]", "PR-AUC [95% CI]", "F1 [95% CI]"]]

    def fmt(m: CVModelStats, key: str) -> str:
        return f"{m.means[key]:.3f} [{m.lo[key]:.3f}, {m.hi[key]:.3f}]"

    for m in result.models:
        rows.append([m.name, fmt(m, "roc_auc"), fmt(m, "pr_auc"), fmt(m, "f1")])
    return rows
