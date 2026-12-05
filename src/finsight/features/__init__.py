"""Feature engineering subpackage (vectorized GAF and leak-free tabular features)."""

from finsight.features.gaf import (
    GAFEncoder,
    GAFMode,
    encode_gaf_numpy,
    encode_gaf_torch,
    normalize_windows_numpy,
    prices_to_log_returns,
)
from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features

__all__ = [
    "GAFEncoder",
    "GAFMode",
    "TABULAR_FEATURE_NAMES",
    "encode_gaf_numpy",
    "encode_gaf_torch",
    "extract_tabular_features",
    "normalize_windows_numpy",
    "prices_to_log_returns",
]
