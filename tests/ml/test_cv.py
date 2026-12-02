"""Grouped k-fold CV with bootstrap CIs on the synthetic corpus."""

from __future__ import annotations

from nephoscan.ml.compare import (
    cross_validate_models,
    cv_summary_rows,
    cv_to_json,
    save_cv,
)
from nephoscan.ml.synthetic import generate


def test_cv_runs_and_shape() -> None:
    samples = generate(n_repos=6, per_repo=40, positive_rate=0.25, seed=1)
    result = cross_validate_models(samples, k=3, seed=1, n_boot=200)

    assert result.n_folds == 3
    assert result.models
    names = {m.name for m in result.models}
    assert {"logreg", "gbm", "random_forest", "linear_svm", "knn", "mlp", "ensemble_lr_gbm"} <= names

    for m in result.models:
        for key in ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"):
            assert key in m.means
            assert m.lo[key] <= m.means[key] <= m.hi[key]


def test_cv_json_roundtrip(tmp_path) -> None:
    samples = generate(n_repos=5, per_repo=30, positive_rate=0.25, seed=2)
    result = cross_validate_models(samples, k=3, seed=2, n_boot=200)
    out = save_cv(result, tmp_path)
    assert out.exists()
    rows = cv_summary_rows(result)
    assert rows[0] == ["Model", "ROC-AUC [95% CI]", "PR-AUC [95% CI]", "F1 [95% CI]"]
    assert len(rows) == 1 + len(result.models)

    payload = cv_to_json(result)
    assert payload["n_folds"] == 3
    assert payload["models"]
