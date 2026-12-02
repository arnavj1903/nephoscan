"""End-to-end check that the model comparison runs on the synthetic corpus."""

from __future__ import annotations

from pathlib import Path

from nephoscan.ml.compare import compare_models, save, summary_rows
from nephoscan.ml.synthetic import generate


def test_compare_models_runs_on_synthetic() -> None:
    samples = generate(n_repos=6, per_repo=40, positive_rate=0.2, seed=1)
    result = compare_models(samples, seed=1, test_fraction=0.3)

    names = {m.name for m in result.models}
    assert {"logreg", "gbm", "random_forest", "linear_svm", "knn", "mlp", "ensemble_lr_gbm"} <= names
    assert any(n.startswith("baseline_") for n in names)

    for m in result.models:
        assert 0.0 <= m.roc_auc <= 1.0
        assert 0.0 <= m.pr_auc <= 1.0
        assert 0.0 <= m.accuracy <= 1.0
        assert len(m.confusion) == 2 and len(m.confusion[0]) == 2

    learned = [m for m in result.models if not m.name.startswith("baseline_")]
    assert max(m.pr_auc for m in learned) > 0.5


def test_save_writes_json(tmp_path: Path) -> None:
    samples = generate(n_repos=5, per_repo=30, positive_rate=0.25, seed=2)
    result = compare_models(samples, seed=2, test_fraction=0.3)
    out = save(result, tmp_path)
    assert out.exists()
    rows = summary_rows(result)
    assert rows[0][0] == "Model"
    assert len(rows) == 1 + len(result.models)
