"""Tests for Phase 1 market data acquisition, cleaning, and caching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from finsight.data.acquisition import clean_ohlcv_dataframe, fetch_ticker_data


def test_clean_ohlcv_flattens_multiindex_sorts_deduplicates_and_filters() -> None:
    dates = pd.to_datetime(
        ["2024-01-03", "2024-01-02", "2024-01-02", "2024-01-04", "2024-01-05"],
        utc=True,
    )
    cols = pd.MultiIndex.from_tuples(
        [("Close", "SPY"), ("Open", "SPY"), ("Volume", "SPY")],
        names=["Price", "Ticker"],
    )
    raw = pd.DataFrame(
        {
            ("Close", "SPY"): [102.0, 99.0, 100.0, np.nan, -10.0],
            ("Open", "SPY"): [101.0, 98.5, 99.5, 103.0, 104.0],
            ("Volume", "SPY"): [1000, 900, 950, 800, 700],
        },
        index=dates,
    )
    raw.columns = cols

    cleaned = clean_ohlcv_dataframe(raw, ticker="SPY")

    assert list(cleaned.columns) == ["Open", "Close", "Volume"]
    assert cleaned.index.tz is None
    assert cleaned.index.is_monotonic_increasing
    # Duplicate 2024-01-02 kept last (100.0), NaN and negative rows dropped
    assert len(cleaned) == 2
    assert cleaned.loc[pd.Timestamp("2024-01-02"), "Close"] == pytest.approx(100.0)
    assert cleaned.loc[pd.Timestamp("2024-01-03"), "Close"] == pytest.approx(102.0)


def test_fetch_ticker_data_enforces_auto_adjust_true() -> None:
    with pytest.raises(ValueError, match="auto_adjust=False is disallowed"):
        fetch_ticker_data(
            ticker="SPY",
            start_date="2020-01-01",
            end_date="2021-01-01",
            auto_adjust=False,
        )


def test_fetch_ticker_data_uses_auto_adjust_and_caches(
    tmp_path: Path,
    synthetic_ohlcv_df: pd.DataFrame,
) -> None:
    with patch("finsight.data.acquisition.yf.download", return_value=synthetic_ohlcv_df) as mock_dl:
        df_first = fetch_ticker_data(
            ticker="spy",
            start_date="2020-01-01",
            end_date="2022-06-01",
            cache_dir=tmp_path,
        )
        assert mock_dl.call_count == 1
        _, kwargs = mock_dl.call_args
        assert kwargs["auto_adjust"] is True
        assert kwargs["tickers"] == "SPY"

        # Second call should load directly from local CSV cache without calling yfinance again
        df_second = fetch_ticker_data(
            ticker="SPY",
            start_date="2020-01-01",
            end_date="2022-06-01",
            cache_dir=tmp_path,
        )
        assert mock_dl.call_count == 1
        pd.testing.assert_frame_equal(df_first, df_second, check_freq=False)
