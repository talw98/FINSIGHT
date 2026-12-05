"""Tests for tabular feature extraction and evaluation/backtest metrics."""

from __future__ import annotations

import numpy as np
import pytest

from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.training.metrics import compute_backtest_sharpe, evaluate_predictions


def test_extract_tabular_features_shape_finiteness_and_flat_window_guard() -> None:
    rng = np.random.default_rng(42)
    windows = rng.normal(0.0, 0.01, size=(12, 30))
    windows[3, :] = 0.0  # Flat window edge case

    feats = extract_tabular_features(windows)
    assert feats.shape == (12, len(TABULAR_FEATURE_NAMES))
    assert np.all(np.isfinite(feats))

    # 1D input returns 1D vector matching batch row 0
    single = extract_tabular_features(windows[0])
    assert single.shape == (len(TABULAR_FEATURE_NAMES),)
    np.testing.assert_allclose(single, feats[0], rtol=0.0, atol=1e-12)


def test_extract_tabular_features_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="NaN or Inf"):
        extract_tabular_features(np.array([0.01, np.nan, 0.02, 0.03, 0.04]))

    with pytest.raises(ValueError, match=">= 5"):
        extract_tabular_features(np.array([0.01, 0.02, 0.03]))


def test_backtest_sharpe_non_overlapping_and_transaction_costs() -> None:
    # 50 daily samples -> 10 non-overlapping 5-day periods
    # Alternating +2% and -2% on every 5th step
    forward_returns = np.zeros(50, dtype=np.float64)
    for k in range(10):
        forward_returns[k * 5] = 0.02 if k % 2 == 0 else -0.02

    # Perfect direction oracle: long on positive periods, cash on negative periods
    perfect_probs = np.where(forward_returns > 0.0, 0.9, 0.1)
    sharpe_zero_cost, bh_sharpe, trades = compute_backtest_sharpe(
        perfect_probs,
        forward_returns,
        task="direction",
        horizon=5,
        cost_bps=0.0,
    )
    sharpe_with_cost, _, trades_cost = compute_backtest_sharpe(
        perfect_probs,
        forward_returns,
        task="direction",
        horizon=5,
        cost_bps=10.0,
    )

    assert trades == trades_cost == 10
    assert sharpe_zero_cost > sharpe_with_cost > bh_sharpe

    # Always-cash model -> 0 trades and 0.0 Sharpe
    cash_sharpe, _, cash_trades = compute_backtest_sharpe(
        np.zeros(50),
        forward_returns,
        task="direction",
        horizon=5,
    )
    assert cash_sharpe == 0.0
    assert cash_trades == 0


def test_evaluate_predictions_metrics_for_both_tasks() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    probs = np.array([0.85, 0.15, 0.80, 0.20, 0.90, 0.10, 0.75, 0.25, 0.88, 0.12])
    fwd_returns = np.array([0.01, -0.01, 0.02, -0.02, 0.015, -0.01, 0.01, -0.01, 0.02, -0.015])

    report_dir = evaluate_predictions(y_true, probs, fwd_returns, task="direction", horizon=1)
    assert report_dir.roc_auc == pytest.approx(1.0)
    assert report_dir.accuracy == pytest.approx(1.0)
    assert report_dir.f1 == pytest.approx(1.0)
    assert report_dir.brier_score < 0.05
    assert report_dir.net_sharpe > 0.0

    # For volatility_regime: class 1 = high vol -> model goes to cash on class 1, long on class 0
    report_vol = evaluate_predictions(
        y_true, probs, fwd_returns, task="volatility_regime", horizon=1
    )
    assert report_vol.roc_auc == pytest.approx(1.0)
    assert report_vol.num_trades > 0
