"""Tests for leak-proof windowing, exact H-day label alignment, and mandatory purge gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finsight.data.windowing import (
    assert_no_temporal_leakage,
    build_windows_from_slice,
    chronological_split,
    walk_forward_splits,
)


def test_exact_horizon_alignment_fixes_off_by_one_for_prices_and_log_returns() -> None:
    """Verify future target uses price[t + H] (never price[t + H + 1])."""
    # Construct 12 days: prices rise steadily until day 8, then crash on day 9.
    # For W=3, H=5:
    # - log_returns sample 0 uses raw prices[0..3] (decision day t=3, future day t+H=8 -> UP)
    # - log_returns sample 1 uses raw prices[1..4] (decision day t=4, future day t+H=9 -> DOWN)
    prices = np.array(
        [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 120.0, 50.0, 51.0, 52.0],
        dtype=np.float64,
    )
    dates = pd.bdate_range("2024-01-01", periods=len(prices)).to_numpy(dtype="datetime64[ns]")

    split_lr = build_windows_from_slice(
        prices,
        dates,
        window_length=3,
        horizon=5,
        stride=1,
        input_representation="log_returns",
        task="direction",
    )
    # Expected sample count: len(prices) - (W+1) - H + 1 = 12 - 4 - 5 + 1 = 4
    assert split_lr.num_samples == 4
    assert split_lr.windows.shape == (4, 3)
    assert split_lr.raw_price_windows.shape == (4, 4)

    # Sample 0: decision idx=3 (price=103), future idx=8 (price=120) -> UP
    assert split_lr.input_start_indices[0] == 0
    assert split_lr.decision_indices[0] == 3
    assert split_lr.future_indices[0] == 8
    assert np.all(split_lr.future_indices - split_lr.decision_indices == 5)
    assert split_lr.labels[0] == 1
    assert split_lr.targets_continuous[0] == pytest.approx((120.0 - 103.0) / 103.0)

    # Sample 1: decision idx=4 (price=104), future idx=9 (price=50) -> DOWN
    assert split_lr.decision_indices[1] == 4
    assert split_lr.future_indices[1] == 9
    assert split_lr.labels[1] == 0
    assert split_lr.targets_continuous[1] == pytest.approx((50.0 - 104.0) / 104.0)

    # Verify log-returns match np.diff(np.log(raw_price_window))
    np.testing.assert_allclose(
        split_lr.windows[0],
        np.diff(np.log(prices[0:4])),
        rtol=0.0,
        atol=1e-15,
    )

    # Also verify input_representation="prices"
    split_px = build_windows_from_slice(
        prices,
        dates,
        window_length=3,
        horizon=5,
        stride=1,
        input_representation="prices",
        task="direction",
    )
    # Expected sample count: 12 - 3 - 5 + 1 = 5
    assert split_px.num_samples == 5
    assert split_px.decision_indices[0] == 2
    assert split_px.future_indices[0] == 7
    assert np.all(split_px.future_indices - split_px.decision_indices == 5)
    assert split_px.targets_continuous[0] == pytest.approx((107.0 - 102.0) / 102.0)


def test_chronological_split_enforces_mandatory_purge_gap(
    synthetic_ohlcv_df: pd.DataFrame,
) -> None:
    window_length = 30
    horizon = 5
    purge_gap = window_length + horizon  # 35

    # Must reject purge_gap < W + H
    with pytest.raises(ValueError, match="purge_gap"):
        chronological_split(
            synthetic_ohlcv_df,
            window_length=window_length,
            horizon=horizon,
            purge_gap=purge_gap - 1,
        )

    dataset = chronological_split(
        synthetic_ohlcv_df,
        window_length=window_length,
        horizon=horizon,
        purge_gap=purge_gap,
        task="direction",
    )

    assert dataset.train.num_samples > 0
    assert dataset.val.num_samples > 0
    assert dataset.test.num_samples > 0

    # Strict index gap >= W + H untouched days between train->val and val->test
    gap_train_val = (
        int(dataset.val.input_start_indices.min()) - int(dataset.train.future_indices.max()) - 1
    )
    gap_val_test = (
        int(dataset.test.input_start_indices.min()) - int(dataset.val.future_indices.max()) - 1
    )
    assert gap_train_val >= purge_gap
    assert gap_val_test >= purge_gap

    # Strict date ordering with zero overlap
    assert dataset.train.future_dates.max() < dataset.val.input_start_dates.min()
    assert dataset.val.future_dates.max() < dataset.test.input_start_dates.min()

    # Explicit invariant helper passes
    assert_no_temporal_leakage(dataset.train, dataset.val, purge_gap)
    assert_no_temporal_leakage(dataset.val, dataset.test, purge_gap)


def test_assert_no_temporal_leakage_catches_overlapping_splits(
    synthetic_ohlcv_df: pd.DataFrame,
) -> None:
    prices = synthetic_ohlcv_df["Close"].to_numpy()
    dates = synthetic_ohlcv_df.index.to_numpy(dtype="datetime64[ns]")

    earlier = build_windows_from_slice(prices[:200], dates[:200], window_length=30, horizon=5)
    # Contrived leaky split starting only 5 days after earlier ended (< 35 purge gap)
    later = build_windows_from_slice(
        prices[205:320], dates[205:320], window_length=30, horizon=5, index_offset=205
    )

    with pytest.raises(AssertionError, match="Temporal leakage detected"):
        assert_no_temporal_leakage(earlier, later, min_purge_gap=35)


@pytest.mark.parametrize("mode", ["expanding", "rolling"])
def test_walk_forward_splits_enforce_purge_gap_and_mode(
    synthetic_ohlcv_df: pd.DataFrame,
    mode: str,
) -> None:
    window_length = 20
    horizon = 5
    purge_gap = 25

    folds = walk_forward_splits(
        synthetic_ohlcv_df,
        window_length=window_length,
        horizon=horizon,
        mode=mode,  # type: ignore[arg-type]
        n_folds=4,
        min_train_days=200,
        val_days=80,
        step_days=60,
        purge_gap=purge_gap,
    )

    assert len(folds) == 4
    for fold in folds:
        assert_no_temporal_leakage(fold.train, fold.val, purge_gap)
        if mode == "expanding":
            assert int(fold.train.input_start_indices.min()) == 0
        else:
            # Rolling folds slide their start forward on subsequent folds
            assert int(fold.train.input_start_indices.min()) == fold.fold_id * 60

    if mode == "expanding":
        assert folds[-1].train.num_samples > folds[0].train.num_samples
    else:
        assert folds[-1].train.num_samples == folds[0].train.num_samples


def test_volatility_regime_threshold_fit_strictly_on_train(
    regime_shift_df: pd.DataFrame,
) -> None:
    """Ensure High/Low volatility threshold is estimated ONLY on train, avoiding leakage."""
    dataset = chronological_split(
        regime_shift_df,
        window_length=20,
        horizon=5,
        purge_gap=25,
        train_ratio=0.55,
        val_ratio=0.20,
        test_ratio=0.25,
        task="volatility_regime",
        volatility_quantile=0.5,
    )

    assert dataset.train.volatility_threshold is not None
    assert dataset.val.volatility_threshold == dataset.train.volatility_threshold
    assert dataset.test.volatility_threshold == dataset.train.volatility_threshold

    # Train should be ~50% High volatility; test (10x higher vol regime) should be ~100% High!
    assert 0.45 <= float(dataset.train.labels.mean()) <= 0.55
    assert float(dataset.test.labels.mean()) > 0.90


def test_direction_dead_zone_neutral_filtering(synthetic_ohlcv_df: pd.DataFrame) -> None:
    dataset_all = chronological_split(
        synthetic_ohlcv_df,
        window_length=20,
        horizon=5,
        purge_gap=25,
        return_threshold=0.0,
        drop_neutral_zone=False,
    )
    dataset_filtered = chronological_split(
        synthetic_ohlcv_df,
        window_length=20,
        horizon=5,
        purge_gap=25,
        return_threshold=0.01,
        drop_neutral_zone=True,
    )

    assert dataset_filtered.train.num_samples < dataset_all.train.num_samples
    assert np.all(np.abs(dataset_filtered.train.targets_continuous) > 0.01)
