"""Leak-proof expanding walk-forward evaluation and reference drift statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from finsight.data.windowing import WindowedSplit, assert_no_temporal_leakage


@dataclass(frozen=True)
class FoldMetricSummary:
    """Mean and standard deviation of metrics aggregated across walk-forward folds."""

    model: str
    params: int
    n_folds: int
    roc_auc_mean: float
    roc_auc_std: float
    f1_mean: float
    f1_std: float
    accuracy_mean: float
    accuracy_std: float
    brier_mean: float
    brier_std: float
    net_sharpe_mean: float
    net_sharpe_std: float
    buy_and_hold_sharpe_mean: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "params": self.params,
            "n_folds": self.n_folds,
            "roc_auc_mean": self.roc_auc_mean,
            "roc_auc_std": self.roc_auc_std,
            "f1_mean": self.f1_mean,
            "f1_std": self.f1_std,
            "accuracy_mean": self.accuracy_mean,
            "accuracy_std": self.accuracy_std,
            "brier_mean": self.brier_mean,
            "brier_std": self.brier_std,
            "net_sharpe_mean": self.net_sharpe_mean,
            "net_sharpe_std": self.net_sharpe_std,
            "buy_and_hold_sharpe_mean": self.buy_and_hold_sharpe_mean,
        }


def _slice_windowed_split(split: WindowedSplit, mask: np.ndarray) -> WindowedSplit:
    return WindowedSplit(
        windows=split.windows[mask],
        raw_price_windows=split.raw_price_windows[mask],
        labels=split.labels[mask],
        targets_continuous=split.targets_continuous[mask],
        input_start_indices=split.input_start_indices[mask],
        decision_indices=split.decision_indices[mask],
        future_indices=split.future_indices[mask],
        input_start_dates=split.input_start_dates[mask],
        decision_dates=split.decision_dates[mask],
        future_dates=split.future_dates[mask],
        volatility_threshold=split.volatility_threshold,
    )


def split_train_for_early_stopping(
    train_split: WindowedSplit,
    *,
    purge_gap: int,
    val_fraction: float = 0.15,
    min_val_samples: int = 32,
) -> tuple[WindowedSplit, WindowedSplit]:
    """Carve a purged chronological early-stopping split strictly inside a training fold.

    Prevents early-stopping leakage into the outer walk-forward test fold by holding out
    the tail of ``train_split`` separated by at least ``purge_gap`` untouched trading days.
    """
    n_total = train_split.num_samples
    n_val = max(min_val_samples, int(round(n_total * val_fraction)))
    if n_val >= n_total:
        raise ValueError(
            f"train_split has only {n_total} samples, too small to carve {n_val} val samples"
        )

    val_mask = np.zeros(n_total, dtype=bool)
    val_mask[n_total - n_val :] = True
    inner_val = _slice_windowed_split(train_split, val_mask)

    earliest_val_input_idx = int(inner_val.input_start_indices.min())
    # Require >= purge_gap untouched trading days between inner_train.future_idx and inner_val.input_start_idx
    max_allowed_train_future_idx = earliest_val_input_idx - purge_gap - 1
    train_mask = train_split.future_indices <= max_allowed_train_future_idx
    if not np.any(train_mask):
        raise ValueError(
            f"No inner training samples remain after enforcing purge_gap={purge_gap} "
            f"inside train_split of length {n_total}"
        )

    inner_train = _slice_windowed_split(train_split, train_mask)
    assert_no_temporal_leakage(inner_train, inner_val, purge_gap)
    return inner_train, inner_val


def aggregate_fold_reports(
    model_name: str,
    params: int,
    fold_reports: list[dict[str, float | int]],
) -> FoldMetricSummary:
    """Aggregate per-fold EvaluationReport dicts into mean ± std summary statistics."""
    if not fold_reports:
        raise ValueError(f"No fold reports provided for model={model_name!r}")

    def _stats(key: str) -> tuple[float, float]:
        vals = np.array([float(r[key]) for r in fold_reports], dtype=np.float64)
        std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        return float(np.mean(vals)), std

    auc_m, auc_s = _stats("roc_auc")
    f1_m, f1_s = _stats("f1")
    acc_m, acc_s = _stats("accuracy")
    brier_m, brier_s = _stats("brier_score")
    sharpe_m, sharpe_s = _stats("net_sharpe")
    bh_m, _ = _stats("buy_and_hold_sharpe")

    return FoldMetricSummary(
        model=model_name,
        params=params,
        n_folds=len(fold_reports),
        roc_auc_mean=auc_m,
        roc_auc_std=auc_s,
        f1_mean=f1_m,
        f1_std=f1_s,
        accuracy_mean=acc_m,
        accuracy_std=acc_s,
        brier_mean=brier_m,
        brier_std=brier_s,
        net_sharpe_mean=sharpe_m,
        net_sharpe_std=sharpe_s,
        buy_and_hold_sharpe_mean=bh_m,
    )


def compute_reference_input_stats(windows: np.ndarray) -> dict[str, Any]:
    """Compute reference training window statistics saved alongside production checkpoints.

    Used by Phase 6 FastAPI ``GET /metrics`` to detect live input distribution drift.
    """
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D windows array, got shape {arr.shape}")

    per_win_mean = np.mean(arr, axis=1)
    per_win_vol = np.std(arr, axis=1, ddof=1)
    quantiles = [0.05, 0.25, 0.50, 0.75, 0.95]

    return {
        "num_reference_windows": int(arr.shape[0]),
        "window_length": int(arr.shape[1]),
        "global_return_mean": float(np.mean(arr)),
        "global_return_std": float(np.std(arr)),
        "window_mean_avg": float(np.mean(per_win_mean)),
        "window_mean_std": float(np.std(per_win_mean, ddof=1)),
        "window_mean_quantiles": {
            f"q{int(q * 100):02d}": float(np.quantile(per_win_mean, q)) for q in quantiles
        },
        "window_vol_avg": float(np.mean(per_win_vol)),
        "window_vol_std": float(np.std(per_win_vol, ddof=1)),
        "window_vol_quantiles": {
            f"q{int(q * 100):02d}": float(np.quantile(per_win_vol, q)) for q in quantiles
        },
    }
