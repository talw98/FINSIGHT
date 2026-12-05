"""Feature engineering subpackage (vectorized Gramian Angular Fields)."""

from finsight.features.gaf import (
    GAFEncoder,
    GAFMode,
    encode_gaf_numpy,
    encode_gaf_torch,
    normalize_windows_numpy,
    prices_to_log_returns,
)

__all__ = [
    "GAFEncoder",
    "GAFMode",
    "encode_gaf_numpy",
    "encode_gaf_torch",
    "normalize_windows_numpy",
    "prices_to_log_returns",
]
