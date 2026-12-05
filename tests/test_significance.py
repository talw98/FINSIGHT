"""Unit tests for paired DeLong test and contiguous block bootstrap significance tests."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from finsight.training.significance import paired_block_bootstrap, paired_delong_test


def test_paired_delong_exact_auc_symmetry_and_identical_models() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=400, dtype=np.int64)
    # Scores with ties to verify midrank handling
    scores_a = np.round(y * 0.6 + rng.normal(0.0, 0.35, size=400), 2)
    scores_b = np.round(y * 0.35 + rng.normal(0.0, 0.45, size=400), 2)

    res_ab = paired_delong_test(y, scores_a, scores_b)
    res_ba = paired_delong_test(y, scores_b, scores_a)

    # Exact match with sklearn roc_auc_score even with ties
    assert res_ab.auc_a == pytest.approx(roc_auc_score(y, scores_a), abs=1e-12)
    assert res_ab.auc_b == pytest.approx(roc_auc_score(y, scores_b), abs=1e-12)

    # Antisymmetry under swapping A and B
    assert res_ab.auc_diff == pytest.approx(-res_ba.auc_diff, abs=1e-12)
    assert res_ab.z_stat == pytest.approx(-res_ba.z_stat, abs=1e-12)
    assert res_ab.p_value == pytest.approx(res_ba.p_value, abs=1e-12)
    assert res_ab.ci_low < res_ab.auc_diff < res_ab.ci_high
    # Clearly stronger model A should be statistically significant
    assert res_ab.auc_diff > 0.0
    assert res_ab.p_value < 0.01

    # Identical models -> zero difference, z=0, p=1
    res_same = paired_delong_test(y, scores_a, scores_a)
    assert res_same.auc_diff == 0.0
    assert res_same.z_stat == 0.0
    assert res_same.p_value == 1.0


def test_paired_block_bootstrap_detects_real_gap_and_ties() -> None:
    rng = np.random.default_rng(101)
    n = 400
    y = rng.integers(0, 2, size=n, dtype=np.int64)
    # Well-calibrated strong model vs noisy weak model
    probs_strong = np.clip(np.where(y == 1, 0.78, 0.22) + rng.normal(0.0, 0.12, size=n), 0.01, 0.99)
    probs_weak = np.clip(np.where(y == 1, 0.56, 0.44) + rng.normal(0.0, 0.18, size=n), 0.01, 0.99)

    res = paired_block_bootstrap(
        y,
        probs_strong,
        probs_weak,
        block_size=10,
        n_bootstrap=400,
        seed=42,
    )
    assert res.auc_diff > 0.15
    assert res.auc_ci_low > 0.0
    assert res.auc_p_value < 0.01
    # Strong model has strictly lower (better) Brier score -> negative brier_diff
    assert res.brier_diff < -0.05
    assert res.brier_ci_high < 0.0
    assert res.brier_p_value < 0.01

    # Identical models -> zero diff and CI collapsed at 0
    res_tie = paired_block_bootstrap(
        y,
        probs_strong,
        probs_strong,
        block_size=10,
        n_bootstrap=200,
        seed=42,
    )
    assert res_tie.auc_diff == 0.0
    assert res_tie.brier_diff == 0.0


def test_significance_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="equal length"):
        paired_delong_test(np.array([0, 1, 0]), np.array([0.2, 0.8]), np.array([0.3, 0.7, 0.4]))

    with pytest.raises(ValueError, match="both positive and negative"):
        paired_delong_test(
            np.ones(10, dtype=np.int64), np.linspace(0, 1, 10), np.linspace(1, 0, 10)
        )

    with pytest.raises(ValueError, match="block_size"):
        paired_block_bootstrap(
            np.array([0, 1, 0, 1, 0, 1]),
            np.full(6, 0.5),
            np.full(6, 0.5),
            block_size=0,
            n_bootstrap=100,
        )
