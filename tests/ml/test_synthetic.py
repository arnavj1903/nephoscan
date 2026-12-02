"""Synthetic corpus shape and determinism."""

from __future__ import annotations

from nephoscan.ml.diff import parse_unified_diff
from nephoscan.ml.synthetic import generate


def test_synthetic_counts_and_classes() -> None:
    samples = generate(n_repos=5, per_repo=40, positive_rate=0.25, seed=0)
    assert len(samples) == 5 * 40
    assert 0 < sum(s.label for s in samples) < len(samples)
    repos = {s.repo for s in samples}
    assert len(repos) == 5


def test_synthetic_is_deterministic() -> None:
    a = generate(n_repos=4, per_repo=20, seed=7)
    b = generate(n_repos=4, per_repo=20, seed=7)
    assert [s.diff for s in a] == [s.diff for s in b]
    assert [s.label for s in a] == [s.label for s in b]


def test_synthetic_diffs_parse() -> None:
    for s in generate(n_repos=3, per_repo=10, seed=3):
        fds = parse_unified_diff(s.diff)
        assert fds and fds[0].hunks
