"""CSV upload validation, bundled SPY sample window loading, and plain-English driver summaries."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_SAMPLES_PATH = Path(__file__).resolve().parent / "sample_windows.json"
PRICE_COLUMN_PRIORITY: tuple[str, ...] = (
    "adj close",
    "adj_close",
    "adjusted_close",
    "close",
    "price",
)
DATE_COLUMN_CANDIDATES: tuple[str, ...] = ("date", "timestamp", "datetime", "time")
MIN_WINDOW_PRICES = 31


class CSVValidationError(ValueError):
    """Actionable user-facing validation error for uploaded CSV files."""


@dataclass(frozen=True)
class SampleWindow:
    """Curated historical 31-day SPY price window bundled for out-of-the-box demos."""

    id: str
    label: str
    description: str
    ticker: str
    start_date: str
    end_date: str
    annualized_vol_pct: float
    cumulative_return_pct: float
    dates: tuple[str, ...]
    prices: tuple[float, ...]


@dataclass(frozen=True)
class ParsedPriceSeries:
    """Validated chronological price series parsed from a user-uploaded CSV."""

    dates: list[str]
    prices: list[float]
    source_column: str
    total_rows_read: int
    dropped_na_rows: int
    used_window_dates: list[str]
    used_window_prices: list[float]


def load_sample_windows(path: Path | None = None) -> list[SampleWindow]:
    """Load the bundled real SPY historical regime windows from JSON."""
    fixture_path = path or DEFAULT_SAMPLES_PATH
    if not fixture_path.is_file():
        raise FileNotFoundError(f"Bundled sample windows fixture not found: {fixture_path}")

    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    samples: list[SampleWindow] = []
    for item in raw.get("samples", []):
        samples.append(
            SampleWindow(
                id=str(item["id"]),
                label=str(item["label"]),
                description=str(item["description"]),
                ticker=str(item.get("ticker", "SPY")),
                start_date=str(item["start_date"]),
                end_date=str(item["end_date"]),
                annualized_vol_pct=float(item["annualized_vol_pct"]),
                cumulative_return_pct=float(item["cumulative_return_pct"]),
                dates=tuple(str(d) for d in item["dates"]),
                prices=tuple(float(p) for p in item["prices"]),
            )
        )
    if not samples:
        raise ValueError(f"No sample windows found in {fixture_path}")
    return samples


def sample_window_to_csv_bytes(sample: SampleWindow) -> bytes:
    """Serialize a bundled sample window to a clean ``Date,Close`` CSV for user download."""
    df = pd.DataFrame({"Date": list(sample.dates), "Close": list(sample.prices)})
    csv_str: str = str(df.to_csv(index=False))
    return csv_str.encode("utf-8")


def _detect_column(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    normalized = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    return None


def parse_uploaded_csv(
    content: bytes | str,
    *,
    min_length: int = MIN_WINDOW_PRICES,
) -> ParsedPriceSeries:
    """Parse and validate a user-uploaded CSV containing chronological closing prices.

    Auto-detects ``Adj Close``, ``Close``, ``close``, or ``price``, drops NaN rows,
    rejects non-finite or non-positive values, and enforces at least ``min_length``
    (default 31) valid prices.
    """
    if isinstance(content, bytes):
        if not content.strip():
            raise CSVValidationError("Uploaded CSV file is empty.")
        buffer: io.StringIO = io.StringIO(content.decode("utf-8", errors="replace"))
    else:
        if not content.strip():
            raise CSVValidationError("Uploaded CSV content is empty.")
        buffer = io.StringIO(content)

    try:
        df = pd.read_csv(buffer)
    except Exception as exc:
        raise CSVValidationError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise CSVValidationError("CSV file contains zero data rows.")

    col_names = [str(c) for c in df.columns]
    price_col = _detect_column(col_names, PRICE_COLUMN_PRIORITY)
    if price_col is None:
        raise CSVValidationError(
            "Could not find a price column. Expected one of: Adj Close, Close, close, or price. "
            f"Found columns: {col_names}"
        )

    date_col = _detect_column(col_names, DATE_COLUMN_CANDIDATES)
    total_rows = int(len(df))

    raw_numeric = pd.to_numeric(df[price_col], errors="coerce")
    na_mask = raw_numeric.isna()
    dropped_na = int(na_mask.sum())

    valid_df = df.loc[~na_mask].copy()
    valid_prices = raw_numeric.loc[~na_mask].to_numpy(dtype=np.float64)

    if valid_prices.size == 0:
        raise CSVValidationError(f"Column '{price_col}' has no valid numeric values.")

    if not np.all(np.isfinite(valid_prices)):
        raise CSVValidationError(
            f"Column '{price_col}' contains infinite values. Please provide finite positive prices."
        )
    if np.any(valid_prices <= 0.0):
        bad_count = int(np.sum(valid_prices <= 0.0))
        raise CSVValidationError(
            f"Column '{price_col}' contains {bad_count} non-positive (<= 0) price(s). "
            "Log-returns require strictly positive prices."
        )

    if valid_prices.size < min_length:
        raise CSVValidationError(
            f"Need at least {min_length} valid price rows (W + 1 = 31 for 30 daily log-returns), "
            f"but only found {valid_prices.size} valid row(s)."
        )

    if date_col is not None:
        dates = [str(v) for v in valid_df[date_col].tolist()]
    else:
        dates = [f"Day {i + 1}" for i in range(valid_prices.size)]

    prices_list = [float(p) for p in valid_prices.tolist()]
    return ParsedPriceSeries(
        dates=dates,
        prices=prices_list,
        source_column=price_col,
        total_rows_read=total_rows,
        dropped_na_rows=dropped_na,
        used_window_dates=dates[-min_length:],
        used_window_prices=prices_list[-min_length:],
    )


FEATURE_HUMAN_LABELS: dict[str, str] = {
    "vol_rms_full": "30-day RMS volatility",
    "vol_std_full": "30-day return std",
    "vol_std_10d": "10-day recent volatility",
    "vol_std_5d": "5-day short-term volatility",
    "downside_vol_full": "30-day downside volatility",
    "upside_vol_full": "30-day upside volatility",
    "max_drawdown_full": "30-day max drawdown",
    "iqr_ret_full": "return interquartile range",
    "min_ret_full": "worst single-day drop",
    "max_ret_full": "largest single-day gain",
    "cum_ret_full": "30-day cumulative return",
    "cum_ret_10d": "10-day cumulative return",
    "cum_ret_5d": "5-day cumulative return",
    "last_ret_1d": "latest 1-day return",
    "mean_ret_full": "30-day mean return",
    "vol_ratio_5d_full": "5d/30d volatility ratio",
    "vol_ratio_10d_full": "10d/30d volatility ratio",
    "pos_frac_full": "fraction of positive days (30d)",
    "pos_frac_10d": "fraction of positive days (10d)",
    "skew_full": "return skewness",
    "trend_slope_full": "30-day trend slope",
    "autocorr_lag1": "lag-1 return autocorrelation",
}


def summarize_top_drivers_text(attributions: dict[str, Any], regime: str) -> str:
    """Build a concise 1–2 sentence plain-English summary of top white-box log-odds drivers."""
    top_pos = attributions.get("top_positive", [])[:2]
    top_neg = attributions.get("top_negative", [])[:2]

    def _fmt(items: list[dict[str, Any]]) -> str:
        parts = []
        for item in items:
            raw_name = str(item["name"])
            pretty = FEATURE_HUMAN_LABELS.get(raw_name, raw_name)
            parts.append(f"**{pretty}** (`{float(item['contribution']):+.2f}` log-odds)")
        return " and ".join(parts)

    sentences: list[str] = []
    if regime == "HIGH_VOL":
        if top_pos:
            sentences.append(
                f"The forecast leans **HIGH_VOL** primarily because {_fmt(top_pos)} pushed "
                "predicted risk upward."
            )
        if top_neg:
            sentences.append(
                f"Partially offsetting this, {_fmt(top_neg)} acted as calming signals."
            )
    else:
        if top_neg:
            sentences.append(
                f"The forecast leans **LOW_VOL** primarily because {_fmt(top_neg)} signaled "
                "contained market turbulence."
            )
        if top_pos:
            sentences.append(
                f"On the upside risk side, {_fmt(top_pos)} added modest upward pressure."
            )

    return (
        " ".join(sentences)
        or "Feature contributions are nearly balanced around the model intercept."
    )
