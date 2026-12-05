"""Leak-free tabular feature extraction strictly from windowed log-returns."""

from __future__ import annotations

import numpy as np

TABULAR_FEATURE_NAMES: tuple[str, ...] = (
    "cum_ret_full",
    "cum_ret_10d",
    "cum_ret_5d",
    "last_ret_1d",
    "mean_ret_full",
    "vol_std_full",
    "vol_rms_full",
    "vol_std_10d",
    "vol_std_5d",
    "vol_ratio_5d_full",
    "vol_ratio_10d_full",
    "pos_frac_full",
    "pos_frac_10d",
    "downside_vol_full",
    "upside_vol_full",
    "min_ret_full",
    "max_ret_full",
    "iqr_ret_full",
    "skew_full",
    "max_drawdown_full",
    "trend_slope_full",
    "autocorr_lag1",
)


def extract_tabular_features(windows: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Extract domain-relevant financial features strictly within each 1D return window.

    Args:
        windows: Array of shape ``(N, W)`` (or ``(W,)``) containing daily log-returns.
        eps: Numerical stability constant for divisions.

    Returns:
        Feature matrix of shape ``(N, len(TABULAR_FEATURE_NAMES))`` (or 1D for single window),
        with guaranteed finite ``float64`` values.
    """
    arr = np.asarray(windows, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"windows must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[1] < 5:
        raise ValueError(f"Window length must be >= 5 for tabular features, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("windows contain NaN or Inf values")

    n_samples, width = arr.shape
    w10 = min(10, width)
    w5 = min(5, width)

    cum_ret_full = np.sum(arr, axis=1)
    cum_ret_10d = np.sum(arr[:, -w10:], axis=1)
    cum_ret_5d = np.sum(arr[:, -w5:], axis=1)
    last_ret_1d = arr[:, -1]

    mean_ret_full = np.mean(arr, axis=1)
    vol_std_full = np.std(arr, axis=1, ddof=1)
    vol_rms_full = np.sqrt(np.mean(np.square(arr), axis=1))
    vol_std_10d = np.std(arr[:, -w10:], axis=1, ddof=1)
    vol_std_5d = np.std(arr[:, -w5:], axis=1, ddof=1)

    vol_ratio_5d_full = vol_std_5d / (vol_std_full + eps)
    vol_ratio_10d_full = vol_std_10d / (vol_std_full + eps)

    pos_frac_full = np.mean(arr > 0.0, axis=1)
    pos_frac_10d = np.mean(arr[:, -w10:] > 0.0, axis=1)

    neg_returns = np.minimum(arr, 0.0)
    pos_returns = np.maximum(arr, 0.0)
    downside_vol_full = np.sqrt(np.mean(np.square(neg_returns), axis=1))
    upside_vol_full = np.sqrt(np.mean(np.square(pos_returns), axis=1))

    min_ret_full = np.min(arr, axis=1)
    max_ret_full = np.max(arr, axis=1)
    q75 = np.quantile(arr, 0.75, axis=1)
    q25 = np.quantile(arr, 0.25, axis=1)
    iqr_ret_full = q75 - q25

    centered = arr - mean_ret_full[:, None]
    skew_full = np.mean(np.power(centered, 3), axis=1) / (np.power(vol_std_full, 3) + eps)

    # Max drawdown inside the window using cumulative log-return path
    cum_path = np.cumsum(arr, axis=1)
    running_peak = np.maximum.accumulate(cum_path, axis=1)
    drawdowns = np.exp(cum_path - running_peak) - 1.0
    max_drawdown_full = np.min(drawdowns, axis=1)

    # Linear regression slope over cumulative log-return path
    t_axis = np.arange(width, dtype=np.float64)
    t_centered = t_axis - t_axis.mean()
    t_denom = float(np.sum(np.square(t_centered))) + eps
    cum_centered = cum_path - np.mean(cum_path, axis=1, keepdims=True)
    trend_slope_full = np.sum(cum_centered * t_centered[None, :], axis=1) / t_denom

    # Lag-1 return autocorrelation (safe for flat windows)
    r_prev = arr[:, :-1]
    r_next = arr[:, 1:]
    r_prev_c = r_prev - np.mean(r_prev, axis=1, keepdims=True)
    r_next_c = r_next - np.mean(r_next, axis=1, keepdims=True)
    cov = np.sum(r_prev_c * r_next_c, axis=1)
    denom = np.sqrt(np.sum(np.square(r_prev_c), axis=1) * np.sum(np.square(r_next_c), axis=1))
    autocorr_lag1 = np.where(denom > eps, cov / np.where(denom > eps, denom, 1.0), 0.0)

    features = np.column_stack(
        [
            cum_ret_full,
            cum_ret_10d,
            cum_ret_5d,
            last_ret_1d,
            mean_ret_full,
            vol_std_full,
            vol_rms_full,
            vol_std_10d,
            vol_std_5d,
            vol_ratio_5d_full,
            vol_ratio_10d_full,
            pos_frac_full,
            pos_frac_10d,
            downside_vol_full,
            upside_vol_full,
            min_ret_full,
            max_ret_full,
            iqr_ret_full,
            skew_full,
            max_drawdown_full,
            trend_slope_full,
            autocorr_lag1,
        ]
    )
    assert features.shape == (n_samples, len(TABULAR_FEATURE_NAMES))
    return np.asarray(features[0]) if is_1d else features
