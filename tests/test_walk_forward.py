"""Tests for purged inner early-stopping splits, fold aggregation, and drift reference stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finsight.data import assert_no_temporal_leakage, walk_forward_splits
from finsight.training import (
    aggregate_fold_reports,
    compute_reference_input_stats,
    split_train_for_early_stopping,
)


def test_inner_early_stopping_split_enforces_mandatory_purge_gap(
    synthetic_ohlcv_df: pd.DataFrame,
) -> None:
    purge_gap = 25
    folds = walk_forward_splits(
        synthetic_ohlcv_df,
        window_length=20,
        horizon=5,
        mode="expanding",
        n_folds=3,
        min_train_days=260,
        val_days=80,
        step_days=60,
        purge_gap=purge_gap,
        task="volatility_regime",
    )

    for fold in folds:
        inner_train, inner_val = split_train_for_early_stopping(
            fold.train,
            purge_gap=purge_gap,
            val_fraction=0.15,
            min_val_samples=20,
        )
        # Zero leakage between inner_train -> inner_val AND inner_val -> outer fold test
        assert_no_temporal_leakage(inner_train, inner_val, purge_gap)
        assert_no_temporal_leakage(inner_val, fold.val, purge_gap)
        assert inner_train.num_samples > 0
        assert inner_val.num_samples >= 20


def test_aggregate_fold_reports_computes_mean_and_std() -> None:
    reports: list[dict[str, float | int]] = [
        {
            "roc_auc": 0.70,
            "f1": 0.60,
            "accuracy": 0.65,
            "brier_score": 0.20,
            "net_sharpe": 0.80,
            "buy_and_hold_sharpe": 1.00,
        },
        {
            "roc_auc": 0.80,
            "f1": 0.70,
            "accuracy": 0.75,
            "brier_score": 0.16,
            "net_sharpe": 1.20,
            "buy_and_hold_sharpe": 1.40,
        },
    ]
    summary = aggregate_fold_reports("TestModel", 1234, reports)
    assert summary.n_folds == 2
    assert summary.roc_auc_mean == pytest.approx(0.75)
    assert summary.roc_auc_std == pytest.approx(np.std([0.70, 0.80], ddof=1))
    assert summary.brier_mean == pytest.approx(0.18)
    assert summary.buy_and_hold_sharpe_mean == pytest.approx(1.20)


def test_compute_reference_input_stats_quantiles_and_finiteness() -> None:
    rng = np.random.default_rng(42)
    windows = rng.normal(0.0005, 0.012, size=(200, 30))
    stats = compute_reference_input_stats(windows)

    assert stats["num_reference_windows"] == 200
    assert stats["window_length"] == 30
    assert np.isfinite(stats["global_return_mean"])
    assert stats["global_return_std"] > 0.0

    vol_q = stats["window_vol_quantiles"]
    assert vol_q["q05"] <= vol_q["q25"] <= vol_q["q50"] <= vol_q["q75"] <= vol_q["q95"]
