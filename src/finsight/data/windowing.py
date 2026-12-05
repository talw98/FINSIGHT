"""Leak-proof temporal windowing, target construction, and purged splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

TaskName = Literal["direction", "volatility_regime"]
InputRepresentation = Literal["log_returns", "prices"]
WalkForwardMode = Literal["expanding", "rolling"]

TRADING_DAYS_PER_YEAR = 252.0


@dataclass(frozen=True)
class WindowedSplit:
    """Immutable container for a single temporal split (train, val, or test)."""

    windows: np.ndarray  # shape: (N, W)
    raw_price_windows: np.ndarray  # shape: (N, W + 1) if log_returns else (N, W)
    labels: np.ndarray  # shape: (N,), int64 in {0, 1}
    targets_continuous: np.ndarray  # shape: (N,), float64 future return or realized vol
    input_start_indices: np.ndarray  # shape: (N,), raw index of earliest price in window
    decision_indices: np.ndarray  # shape: (N,), raw index t of last observed day
    future_indices: np.ndarray  # shape: (N,), raw index t + H of target horizon end
    input_start_dates: np.ndarray  # shape: (N,), datetime64[ns]
    decision_dates: np.ndarray  # shape: (N,), datetime64[ns]
    future_dates: np.ndarray  # shape: (N,), datetime64[ns]
    volatility_threshold: float | None = None

    @property
    def num_samples(self) -> int:
        return int(self.labels.shape[0])


@dataclass(frozen=True)
class ChronologicalDataset:
    """Strict chronological 3-way split with mandatory purge gaps."""

    train: WindowedSplit
    val: WindowedSplit
    test: WindowedSplit
    purge_gap: int


@dataclass(frozen=True)
class WalkForwardFold:
    """Single expanding or rolling walk-forward validation fold."""

    fold_id: int
    train: WindowedSplit
    val: WindowedSplit
    purge_gap: int


def _validate_prices_and_dates(
    prices: np.ndarray,
    dates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    price_arr = np.asarray(prices, dtype=np.float64)
    date_arr = np.asarray(dates, dtype="datetime64[ns]")

    if price_arr.ndim != 1:
        raise ValueError(f"prices must be 1D, got shape {price_arr.shape}")
    if date_arr.ndim != 1:
        raise ValueError(f"dates must be 1D, got shape {date_arr.shape}")
    if price_arr.shape[0] != date_arr.shape[0]:
        raise ValueError(
            f"prices length ({price_arr.shape[0]}) != dates length ({date_arr.shape[0]})"
        )
    if not np.all(np.isfinite(price_arr)) or np.any(price_arr <= 0.0):
        raise ValueError("All prices must be strictly positive finite numbers")
    if price_arr.shape[0] >= 2 and not np.all(date_arr[1:] > date_arr[:-1]):
        raise ValueError("dates must be strictly increasing in chronological order")

    return price_arr, date_arr


def _extract_prices_and_dates(
    data: pd.DataFrame | pd.Series,
    price_col: str = "Close",
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(data, pd.DataFrame):
        if price_col not in data.columns:
            raise ValueError(f"Column '{price_col}' not found in DataFrame")
        series = data[price_col]
    else:
        series = data

    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Input DataFrame/Series must be indexed by a DatetimeIndex")

    prices = series.to_numpy(dtype=np.float64)
    dates = series.index.to_numpy(dtype="datetime64[ns]")
    return _validate_prices_and_dates(prices, dates)


def validate_purge_gap(purge_gap: int, window_length: int, horizon: int) -> None:
    """Enforce the mandatory purge_gap >= W + H rule."""
    min_required = window_length + horizon
    if purge_gap < min_required:
        raise ValueError(
            f"purge_gap ({purge_gap}) must be >= window_length + horizon "
            f"({window_length} + {horizon} = {min_required}) to prevent temporal leakage"
        )


def assert_no_temporal_leakage(
    earlier: WindowedSplit,
    later: WindowedSplit,
    min_purge_gap: int,
) -> None:
    """Assert zero index/date overlap and a strict >= min_purge_gap buffer between splits."""
    if earlier.num_samples == 0 or later.num_samples == 0:
        raise ValueError("Cannot verify leakage on an empty split")

    max_earlier_future_idx = int(earlier.future_indices.max())
    min_later_input_idx = int(later.input_start_indices.min())
    untouched_days = min_later_input_idx - max_earlier_future_idx - 1

    if untouched_days < min_purge_gap:
        raise AssertionError(
            f"Temporal leakage detected: only {untouched_days} untouched trading days "
            f"between earlier.max(future_idx)={max_earlier_future_idx} and "
            f"later.min(input_start_idx)={min_later_input_idx}; "
            f"required >= {min_purge_gap}"
        )

    max_earlier_future_date = earlier.future_dates.max()
    min_later_input_date = later.input_start_dates.min()
    if max_earlier_future_date >= min_later_input_date:
        raise AssertionError(
            f"Date overlap detected: earlier future date {max_earlier_future_date} "
            f">= later input start date {min_later_input_date}"
        )

    if earlier.decision_dates.max() >= later.decision_dates.min():
        raise AssertionError("Earlier split decision dates are not strictly before later split")


def build_windows_from_slice(
    prices: np.ndarray,
    dates: np.ndarray,
    *,
    window_length: int = 30,
    horizon: int = 5,
    stride: int = 1,
    index_offset: int = 0,
    input_representation: InputRepresentation = "log_returns",
    task: TaskName = "direction",
    return_threshold: float = 0.0,
    drop_neutral_zone: bool = False,
    volatility_threshold: float | None = None,
    volatility_quantile: float = 0.5,
) -> WindowedSplit:
    """Construct sliding windows and aligned targets strictly within a single raw slice.

    Exact alignment (fixing the off-by-one bug in the original spec):
    - For ``input_representation == "log_returns"``:
      - Uses ``W + 1`` raw prices ``prices[i : i + W + 1]`` to yield ``W`` daily log-returns.
      - Decision day ``t = i + W`` (last observed day in the window).
      - Future horizon end ``t + H = i + W + H`` (exactly ``H`` trading days after ``t``).
    - For ``input_representation == "prices"``:
      - Uses ``W`` raw prices ``prices[i : i + W]``.
      - Decision day ``t = i + W - 1``.
      - Future horizon end ``t + H = i + W - 1 + H``.

    For ``task == "volatility_regime"``, if ``volatility_threshold`` is ``None`` it is
    estimated from this slice's continuous realized volatilities (training split only);
    validation/test splits MUST pass the training split's fitted threshold.
    """
    price_arr, date_arr = _validate_prices_and_dates(prices, dates)
    n_days = price_arr.shape[0]

    if window_length < 2:
        raise ValueError(f"window_length must be >= 2, got {window_length}")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    raw_window_size = window_length + 1 if input_representation == "log_returns" else window_length
    min_days_needed = raw_window_size + horizon
    if n_days < min_days_needed:
        raise ValueError(
            f"Slice has {n_days} days, but at least {min_days_needed} days are required "
            f"(raw_window_size={raw_window_size}, horizon={horizon})"
        )

    start_positions = np.arange(0, n_days - raw_window_size - horizon + 1, stride, dtype=np.int64)
    n_samples = int(start_positions.shape[0])

    windows = np.empty((n_samples, window_length), dtype=np.float64)
    raw_price_windows = np.empty((n_samples, raw_window_size), dtype=np.float64)
    targets_continuous = np.empty(n_samples, dtype=np.float64)

    input_start_indices = np.empty(n_samples, dtype=np.int64)
    decision_indices = np.empty(n_samples, dtype=np.int64)
    future_indices = np.empty(n_samples, dtype=np.int64)

    for sample_idx, i in enumerate(start_positions):
        local_end = int(i + raw_window_size - 1)  # decision day t
        local_future = local_end + horizon  # t + H

        raw_win = price_arr[i : i + raw_window_size]
        raw_price_windows[sample_idx] = raw_win

        if input_representation == "log_returns":
            windows[sample_idx] = np.diff(np.log(raw_win))
        else:
            windows[sample_idx] = raw_win

        if task == "direction":
            targets_continuous[sample_idx] = (
                price_arr[local_future] - price_arr[local_end]
            ) / price_arr[local_end]
        else:
            # Future H-day realized volatility from strictly future daily log-returns r_{t+1..t+H}
            future_slice = price_arr[local_end : local_future + 1]
            future_log_rets = np.diff(np.log(future_slice))
            targets_continuous[sample_idx] = float(
                np.sqrt(np.mean(np.square(future_log_rets)) * TRADING_DAYS_PER_YEAR)
            )

        input_start_indices[sample_idx] = index_offset + int(i)
        decision_indices[sample_idx] = index_offset + local_end
        future_indices[sample_idx] = index_offset + local_future

    input_start_dates = date_arr[input_start_indices - index_offset]
    decision_dates = date_arr[decision_indices - index_offset]
    future_dates = date_arr[future_indices - index_offset]

    fitted_vol_threshold: float | None = None
    if task == "direction":
        if drop_neutral_zone and return_threshold > 0.0:
            keep = np.abs(targets_continuous) > return_threshold
            windows = windows[keep]
            raw_price_windows = raw_price_windows[keep]
            targets_continuous = targets_continuous[keep]
            input_start_indices = input_start_indices[keep]
            decision_indices = decision_indices[keep]
            future_indices = future_indices[keep]
            input_start_dates = input_start_dates[keep]
            decision_dates = decision_dates[keep]
            future_dates = future_dates[keep]
            if targets_continuous.shape[0] == 0:
                raise ValueError(
                    "All samples were dropped by neutral-zone filtering; lower return_threshold"
                )
        labels = (targets_continuous > return_threshold).astype(np.int64)
    else:
        fitted_vol_threshold = (
            float(np.quantile(targets_continuous, volatility_quantile))
            if volatility_threshold is None
            else float(volatility_threshold)
        )
        labels = (targets_continuous > fitted_vol_threshold).astype(np.int64)

    return WindowedSplit(
        windows=windows,
        raw_price_windows=raw_price_windows,
        labels=labels,
        targets_continuous=targets_continuous,
        input_start_indices=input_start_indices,
        decision_indices=decision_indices,
        future_indices=future_indices,
        input_start_dates=input_start_dates,
        decision_dates=decision_dates,
        future_dates=future_dates,
        volatility_threshold=fitted_vol_threshold,
    )


def chronological_split(
    data: pd.DataFrame | pd.Series,
    *,
    window_length: int = 30,
    horizon: int = 5,
    stride: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    purge_gap: int | None = None,
    input_representation: InputRepresentation = "log_returns",
    task: TaskName = "direction",
    return_threshold: float = 0.0,
    drop_neutral_zone: bool = False,
    volatility_quantile: float = 0.5,
    price_col: str = "Close",
) -> ChronologicalDataset:
    """Create a leak-proof chronological train/val/test split with mandatory purge gaps.

    Splits the raw price series FIRST, removes ``purge_gap`` (>= W + H) untouched trading
    days between train/val and val/test, builds windows independently inside each partition,
    and fits any task threshold (e.g. volatility median) strictly on the training split.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    effective_purge = window_length + horizon if purge_gap is None else purge_gap
    validate_purge_gap(effective_purge, window_length, horizon)

    prices, dates = _extract_prices_and_dates(data, price_col=price_col)
    n_total = int(prices.shape[0])

    usable_days = n_total - 2 * effective_purge
    raw_window_size = window_length + 1 if input_representation == "log_returns" else window_length
    min_per_split = raw_window_size + horizon
    if usable_days < 3 * min_per_split:
        raise ValueError(
            f"Not enough data ({n_total} days) for 3 purged splits with purge_gap="
            f"{effective_purge} and min_per_split={min_per_split}"
        )

    n_train = int(usable_days * train_ratio)
    n_val = int(usable_days * val_ratio)
    n_test = usable_days - n_train - n_val

    if min(n_train, n_val, n_test) < min_per_split:
        raise ValueError(
            f"Split sizes too small (train={n_train}, val={n_val}, test={n_test}); "
            f"each split needs at least {min_per_split} raw trading days"
        )

    train_start, train_end = 0, n_train
    val_start = train_end + effective_purge
    val_end = val_start + n_val
    test_start = val_end + effective_purge
    test_end = n_total

    train_split = build_windows_from_slice(
        prices[train_start:train_end],
        dates[train_start:train_end],
        window_length=window_length,
        horizon=horizon,
        stride=stride,
        index_offset=train_start,
        input_representation=input_representation,
        task=task,
        return_threshold=return_threshold,
        drop_neutral_zone=drop_neutral_zone,
        volatility_threshold=None,
        volatility_quantile=volatility_quantile,
    )

    # Reuse training split's volatility threshold for val and test (zero target leakage)
    val_split = build_windows_from_slice(
        prices[val_start:val_end],
        dates[val_start:val_end],
        window_length=window_length,
        horizon=horizon,
        stride=stride,
        index_offset=val_start,
        input_representation=input_representation,
        task=task,
        return_threshold=return_threshold,
        drop_neutral_zone=drop_neutral_zone,
        volatility_threshold=train_split.volatility_threshold,
        volatility_quantile=volatility_quantile,
    )

    test_split = build_windows_from_slice(
        prices[test_start:test_end],
        dates[test_start:test_end],
        window_length=window_length,
        horizon=horizon,
        stride=stride,
        index_offset=test_start,
        input_representation=input_representation,
        task=task,
        return_threshold=return_threshold,
        drop_neutral_zone=drop_neutral_zone,
        volatility_threshold=train_split.volatility_threshold,
        volatility_quantile=volatility_quantile,
    )

    assert_no_temporal_leakage(train_split, val_split, effective_purge)
    assert_no_temporal_leakage(val_split, test_split, effective_purge)

    return ChronologicalDataset(
        train=train_split,
        val=val_split,
        test=test_split,
        purge_gap=effective_purge,
    )


def walk_forward_splits(
    data: pd.DataFrame | pd.Series,
    *,
    window_length: int = 30,
    horizon: int = 5,
    stride: int = 1,
    mode: WalkForwardMode = "expanding",
    n_folds: int = 5,
    min_train_days: int = 756,
    val_days: int = 126,
    step_days: int = 126,
    purge_gap: int | None = None,
    input_representation: InputRepresentation = "log_returns",
    task: TaskName = "direction",
    return_threshold: float = 0.0,
    drop_neutral_zone: bool = False,
    volatility_quantile: float = 0.5,
    price_col: str = "Close",
) -> list[WalkForwardFold]:
    """Generate expanding or rolling walk-forward folds with mandatory purge gaps."""
    effective_purge = window_length + horizon if purge_gap is None else purge_gap
    validate_purge_gap(effective_purge, window_length, horizon)

    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")
    if step_days < 1:
        raise ValueError(f"step_days must be >= 1, got {step_days}")

    prices, dates = _extract_prices_and_dates(data, price_col=price_col)
    n_total = int(prices.shape[0])

    raw_window_size = window_length + 1 if input_representation == "log_returns" else window_length
    min_slice_days = raw_window_size + horizon
    if min_train_days < min_slice_days or val_days < min_slice_days:
        raise ValueError(
            f"min_train_days ({min_train_days}) and val_days ({val_days}) must both be >= "
            f"{min_slice_days}"
        )

    folds: list[WalkForwardFold] = []
    for fold_idx in range(n_folds):
        train_end = min_train_days + fold_idx * step_days
        train_start = 0 if mode == "expanding" else train_end - min_train_days
        val_start = train_end + effective_purge
        val_end = val_start + val_days

        if val_end > n_total:
            break

        train_split = build_windows_from_slice(
            prices[train_start:train_end],
            dates[train_start:train_end],
            window_length=window_length,
            horizon=horizon,
            stride=stride,
            index_offset=train_start,
            input_representation=input_representation,
            task=task,
            return_threshold=return_threshold,
            drop_neutral_zone=drop_neutral_zone,
            volatility_threshold=None,
            volatility_quantile=volatility_quantile,
        )

        val_split = build_windows_from_slice(
            prices[val_start:val_end],
            dates[val_start:val_end],
            window_length=window_length,
            horizon=horizon,
            stride=stride,
            index_offset=val_start,
            input_representation=input_representation,
            task=task,
            return_threshold=return_threshold,
            drop_neutral_zone=drop_neutral_zone,
            volatility_threshold=train_split.volatility_threshold,
            volatility_quantile=volatility_quantile,
        )

        assert_no_temporal_leakage(train_split, val_split, effective_purge)
        folds.append(
            WalkForwardFold(
                fold_id=fold_idx,
                train=train_split,
                val=val_split,
                purge_gap=effective_purge,
            )
        )

    if not folds:
        raise ValueError(
            f"Series of length {n_total} is too short for even 1 walk-forward fold "
            f"(needs at least {min_train_days + effective_purge + val_days} days)"
        )

    return folds
