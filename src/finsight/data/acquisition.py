"""Market data acquisition via Yahoo Finance with strict adjustment and caching."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

REQUIRED_PRICE_COL = "Close"
STANDARD_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def _flatten_yfinance_columns(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Flatten MultiIndex columns returned by yfinance >= 0.2.40."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df.copy()

    result = df.copy()
    # yfinance typically returns (PriceField, Ticker) when downloading a single ticker.
    if result.columns.nlevels == 2:
        level_0 = set(result.columns.get_level_values(0))
        level_1 = set(result.columns.get_level_values(1))
        if REQUIRED_PRICE_COL in level_0:
            if ticker is not None and ticker in level_1:
                result = result.xs(ticker, axis=1, level=1)
            else:
                result.columns = result.columns.get_level_values(0)
        elif REQUIRED_PRICE_COL in level_1:
            if ticker is not None and ticker in level_0:
                result = result.xs(ticker, axis=1, level=0)
            else:
                result.columns = result.columns.get_level_values(1)
        else:
            result.columns = result.columns.get_level_values(0)
    else:
        result.columns = result.columns.get_level_values(0)
    return result


def clean_ohlcv_dataframe(df: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Validate, deduplicate, sort, and sanitize an OHLCV DataFrame.

    Ensures:
    - Single-level columns with a valid positive finite ``Close`` column.
    - Timezone-naive, strictly increasing ``DatetimeIndex`` named ``Date``.
    - Duplicate dates removed (keeping the last entry) and invalid rows dropped.
    """
    if df.empty:
        raise ValueError(f"Received empty DataFrame for ticker={ticker!r}")

    cleaned = _flatten_yfinance_columns(df, ticker=ticker)

    # Normalise column names (strip whitespace)
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    if REQUIRED_PRICE_COL not in cleaned.columns:
        raise ValueError(
            f"Missing required column '{REQUIRED_PRICE_COL}'. "
            f"Available columns: {list(cleaned.columns)}"
        )

    # Ensure DatetimeIndex
    if not isinstance(cleaned.index, pd.DatetimeIndex):
        if "Date" in cleaned.columns:
            cleaned["Date"] = pd.to_datetime(cleaned["Date"])
            cleaned = cleaned.set_index("Date")
        else:
            cleaned.index = pd.to_datetime(cleaned.index)

    # Strip timezone info for consistent chronological comparisons across sources
    if cleaned.index.tz is not None:
        cleaned.index = cleaned.index.tz_localize(None)
    cleaned.index.name = "Date"

    # Sort chronologically and drop duplicate timestamps
    cleaned = cleaned.sort_index()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")]

    # Keep available standard OHLCV columns
    keep_cols = [col for col in STANDARD_COLUMNS if col in cleaned.columns]
    cleaned = cleaned[keep_cols].copy()

    # Coerce numeric and remove NaN / non-finite / non-positive Close prices
    for col in keep_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    close = cleaned[REQUIRED_PRICE_COL].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(close) & (close > 0.0)
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        logger.warning("Dropped %d invalid rows for ticker=%s", dropped, ticker)
    cleaned = cleaned.loc[valid_mask]

    if cleaned.empty:
        raise ValueError(f"No valid positive finite price rows remain for ticker={ticker!r}")

    return cleaned


def _cache_file_path(
    cache_dir: Path,
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str,
) -> Path:
    safe_ticker = ticker.replace("/", "_").replace("^", "IDX_")
    return cache_dir / f"{safe_ticker}_{start_date}_{end_date}_{interval}_adj.csv"


def fetch_ticker_data(
    ticker: str,
    start_date: str,
    end_date: str,
    interval: str = "1d",
    auto_adjust: bool = True,
    cache_dir: str | Path | None = "data/raw",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download and clean adjusted OHLCV data for a single ticker via ``yfinance``.

    Args:
        ticker: Financial ticker symbol (e.g., ``"SPY"``, ``"AAPL"``).
        start_date: Inclusive ISO start date (``YYYY-MM-DD``).
        end_date: Exclusive ISO end date (``YYYY-MM-DD``).
        interval: Sampling interval (default ``"1d"``).
        auto_adjust: Must remain ``True`` to prevent split/dividend jump artifacts.
        cache_dir: Optional directory for local CSV caching.
        force_refresh: If ``True``, bypass any cached CSV and re-download.

    Returns:
        Cleaned OHLCV DataFrame indexed by strictly increasing ``Date``.
    """
    if not auto_adjust:
        raise ValueError(
            "auto_adjust=False is disallowed: unadjusted prices introduce artificial "
            "jumps on stock splits and dividends."
        )

    symbol = ticker.strip().upper()
    if not symbol:
        raise ValueError("ticker must be a non-empty string")

    cache_path: Path | None = None
    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = _cache_file_path(cache_root, symbol, start_date, end_date, interval)
        if cache_path.is_file() and not force_refresh:
            logger.info("Loading cached data for %s from %s", symbol, cache_path)
            cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return clean_ohlcv_dataframe(cached, ticker=symbol)

    logger.info(
        "Downloading %s (%s -> %s, interval=%s, auto_adjust=True)",
        symbol,
        start_date,
        end_date,
        interval,
    )
    raw = yf.download(
        tickers=symbol,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=True,
        progress=False,
        actions=False,
    )
    cleaned = clean_ohlcv_dataframe(raw, ticker=symbol)

    if cache_path is not None:
        cleaned.to_csv(cache_path)
        logger.info("Cached %d rows for %s at %s", len(cleaned), symbol, cache_path)

    return cleaned


def fetch_multiple_tickers(
    tickers: list[str],
    start_date: str,
    end_date: str,
    interval: str = "1d",
    auto_adjust: bool = True,
    cache_dir: str | Path | None = "data/raw",
    force_refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch and clean OHLCV datasets for a list of ticker symbols."""
    datasets: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        symbol = ticker.strip().upper()
        datasets[symbol] = fetch_ticker_data(
            ticker=symbol,
            start_date=start_date,
            end_date=end_date,
            interval=interval,
            auto_adjust=auto_adjust,
            cache_dir=cache_dir,
            force_refresh=force_refresh,
        )
    return datasets
