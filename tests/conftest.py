"""Shared deterministic synthetic market data fixtures for FinSight tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_ohlcv_df() -> pd.DataFrame:
    """Deterministic 600-trading-day geometric random walk OHLCV DataFrame."""
    rng = np.random.default_rng(seed=42)
    n_days = 600
    dates = pd.bdate_range(start="2020-01-02", periods=n_days)
    log_returns = rng.normal(loc=0.0004, scale=0.012, size=n_days)
    close = 100.0 * np.exp(np.cumsum(log_returns))

    return pd.DataFrame(
        {
            "Open": close * (1.0 + rng.normal(0.0, 0.002, size=n_days)),
            "High": close * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n_days))),
            "Low": close * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n_days))),
            "Close": close,
            "Volume": rng.integers(1_000_000, 10_000_000, size=n_days),
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )


@pytest.fixture
def regime_shift_df() -> pd.DataFrame:
    """Series with calm volatility in the first 60% and 10x higher volatility afterward."""
    rng = np.random.default_rng(seed=123)
    n_days = 500
    dates = pd.bdate_range(start="2021-01-04", periods=n_days)

    low_vol = rng.normal(loc=0.0, scale=0.002, size=300)
    high_vol = rng.normal(loc=0.0, scale=0.035, size=200)
    log_returns = np.concatenate([low_vol, high_vol])
    close = 100.0 * np.exp(np.cumsum(log_returns))

    return pd.DataFrame(
        {"Close": close},
        index=pd.DatetimeIndex(dates, name="Date"),
    )
