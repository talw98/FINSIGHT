"""Data acquisition and leak-proof temporal windowing."""

from finsight.data.acquisition import (
    clean_ohlcv_dataframe,
    fetch_multiple_tickers,
    fetch_ticker_data,
)
from finsight.data.windowing import (
    ChronologicalDataset,
    WalkForwardFold,
    WindowedSplit,
    assert_no_temporal_leakage,
    build_windows_from_slice,
    chronological_split,
    walk_forward_splits,
)

__all__ = [
    "ChronologicalDataset",
    "WalkForwardFold",
    "WindowedSplit",
    "assert_no_temporal_leakage",
    "build_windows_from_slice",
    "chronological_split",
    "clean_ohlcv_dataframe",
    "fetch_multiple_tickers",
    "fetch_ticker_data",
    "walk_forward_splits",
]
