"""Pure-NumPy standalone fallback for @production 23-param LogReg on Streamlit Community Cloud.

Used automatically when no external FastAPI backend (``API_BASE_URL``) is configured or reachable,
enabling zero-OOM, sub-millisecond inference and live session drift telemetry with zero ML
framework dependencies (no torch, scikit-learn, lightgbm, mlflow, or finsight imports).
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "production_logreg_weights.json"


def _extract_window_features_numpy(log_returns: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Exact pure-NumPy mirror of the 22 in-window tabular features."""
    arr = np.asarray(log_returns, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 5:
        raise ValueError(f"Expected 1D log_returns of length >= 5, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("log_returns contain NaN or Inf values")

    width = int(arr.shape[0])
    w10 = min(10, width)
    w5 = min(5, width)

    cum_ret_full = float(np.sum(arr))
    cum_ret_10d = float(np.sum(arr[-w10:]))
    cum_ret_5d = float(np.sum(arr[-w5:]))
    last_ret_1d = float(arr[-1])

    mean_ret_full = float(np.mean(arr))
    vol_std_full = float(np.std(arr, ddof=1))
    vol_rms_full = float(np.sqrt(np.mean(np.square(arr))))
    vol_std_10d = float(np.std(arr[-w10:], ddof=1))
    vol_std_5d = float(np.std(arr[-w5:], ddof=1))

    vol_ratio_5d_full = vol_std_5d / (vol_std_full + eps)
    vol_ratio_10d_full = vol_std_10d / (vol_std_full + eps)

    pos_frac_full = float(np.mean(arr > 0.0))
    pos_frac_10d = float(np.mean(arr[-w10:] > 0.0))

    neg_returns = np.minimum(arr, 0.0)
    pos_returns = np.maximum(arr, 0.0)
    downside_vol_full = float(np.sqrt(np.mean(np.square(neg_returns))))
    upside_vol_full = float(np.sqrt(np.mean(np.square(pos_returns))))

    min_ret_full = float(np.min(arr))
    max_ret_full = float(np.max(arr))
    iqr_ret_full = float(np.quantile(arr, 0.75) - np.quantile(arr, 0.25))

    centered = arr - mean_ret_full
    skew_full = float(np.mean(np.power(centered, 3)) / (vol_std_full**3 + eps))

    cum_path = np.cumsum(arr)
    running_peak = np.maximum.accumulate(cum_path)
    max_drawdown_full = float(np.min(np.exp(cum_path - running_peak) - 1.0))

    t_axis = np.arange(width, dtype=np.float64)
    t_centered = t_axis - float(np.mean(t_axis))
    t_denom = float(np.sum(np.square(t_centered))) + eps
    cum_centered = cum_path - float(np.mean(cum_path))
    trend_slope_full = float(np.sum(cum_centered * t_centered) / t_denom)

    r_prev = arr[:-1]
    r_next = arr[1:]
    r_prev_c = r_prev - float(np.mean(r_prev))
    r_next_c = r_next - float(np.mean(r_next))
    cov = float(np.sum(r_prev_c * r_next_c))
    denom = float(np.sqrt(np.sum(np.square(r_prev_c)) * np.sum(np.square(r_next_c))))
    autocorr_lag1 = (cov / denom) if denom > eps else 0.0

    return np.array(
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
        ],
        dtype=np.float64,
    )


class StandaloneProductionEngine:
    """Drop-in standalone client matching ``FinSightAPIClient`` for Streamlit Cloud."""

    def __init__(self, weights_path: Path | None = None) -> None:
        path = weights_path or DEFAULT_WEIGHTS_PATH
        if not path.is_file():
            raise FileNotFoundError(f"Embedded @production weights JSON not found: {path}")
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))

        self.task = str(raw["task"])
        self.model_version = str(raw["model_version"])
        self.window_length = int(raw["window_length"])
        self.decision_threshold = float(raw["decision_threshold"])
        self.feature_names: tuple[str, ...] = tuple(str(n) for n in raw["feature_names"])
        self._scaler_mean = np.asarray(raw["scaler_mean"], dtype=np.float64)
        self._scaler_scale = np.asarray(raw["scaler_scale"], dtype=np.float64)
        self._coefs = np.asarray(raw["coefficients"], dtype=np.float64)
        self._intercept = float(raw["intercept"])
        self._ref: dict[str, Any] = dict(raw.get("reference_input_stats", {}))

        self._request_count = 0
        self._predict_count = 0
        self._error_count = 0
        self._label_counts: dict[str, int] = {}
        self._latencies: deque[float] = deque(maxlen=500)
        self._recent_vols: deque[float] = deque(maxlen=500)
        self._recent_means: deque[float] = deque(maxlen=500)
        self._latest_vol_z: float | None = None
        self._latest_mean_z: float | None = None
        self._out_of_range_vol_count = 0
        self._out_of_range_feature_alert_count = 0
        self._drift_alert_active = False
        self._last_alert_reason: str | None = None

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "task": self.task,
            "model_source": "standalone",
            "production_alias": "production",
            "production_model_version": self.model_version,
            "research_vision_enabled": False,
            "research_vision_alias": None,
            "research_vision_model_version": None,
        }

    def predict(
        self,
        prices: list[float],
        *,
        ticker: str | None = None,
        include_vision_gradcam: bool = False,
        top_k_features: int = 5,
    ) -> dict[str, Any]:
        del ticker, include_vision_gradcam
        t0 = time.perf_counter()

        required = self.window_length + 1
        arr = np.asarray(prices, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] < required:
            self._request_count += 1
            self._error_count += 1
            raise ValueError(f"At least {required} prices are required, got {arr.shape}")
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            self._request_count += 1
            self._error_count += 1
            raise ValueError("All prices must be strictly positive finite numbers.")

        window_prices = arr[-required:]
        log_returns = np.diff(np.log(window_prices))
        x_raw = _extract_window_features_numpy(log_returns)
        x_scaled = (x_raw - self._scaler_mean) / self._scaler_scale

        contribs_vec = self._coefs * x_scaled
        raw_logit = float(self._intercept + np.sum(contribs_vec))
        prob_pos = float(1.0 / (1.0 + math.exp(-raw_logit)))
        prob_neg = 1.0 - prob_pos
        label_id = 1 if prob_pos >= self.decision_threshold else 0
        regime = "HIGH_VOL" if label_id == 1 else "LOW_VOL"

        all_contribs: list[dict[str, Any]] = [
            {
                "name": name,
                "raw_value": float(rv),
                "scaled_value": float(sv),
                "coefficient": float(cv),
                "contribution": float(ct),
            }
            for name, rv, sv, cv, ct in zip(
                self.feature_names, x_raw, x_scaled, self._coefs, contribs_vec, strict=True
            )
        ]
        sorted_abs = sorted(all_contribs, key=lambda c: abs(float(c["contribution"])), reverse=True)
        top_pos = sorted(
            (c for c in all_contribs if float(c["contribution"]) > 0.0),
            key=lambda c: float(c["contribution"]),
            reverse=True,
        )[:top_k_features]
        top_neg = sorted(
            (c for c in all_contribs if float(c["contribution"]) < 0.0),
            key=lambda c: float(c["contribution"]),
        )[:top_k_features]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._record_telemetry(
            regime=regime,
            latency_ms=latency_ms,
            window_return_mean=float(np.mean(log_returns)),
            window_vol=float(np.std(log_returns, ddof=1)),
            raw_feature_map={str(c["name"]): float(c["raw_value"]) for c in all_contribs},
        )

        return {
            "task": self.task,
            "model_alias": "production",
            "model_version": self.model_version,
            "model_source": "standalone",
            "regime": regime,
            "label_id": label_id,
            "probability_high_vol": prob_pos,
            "threshold": self.decision_threshold,
            "confidence": float(prob_pos if label_id == 1 else prob_neg),
            "probabilities": {"LOW_VOL": prob_neg, "HIGH_VOL": prob_pos},
            "attributions": {
                "intercept": self._intercept,
                "raw_logit": raw_logit,
                "probability_positive": prob_pos,
                "predicted_label": label_id,
                "decision_threshold": self.decision_threshold,
                "top_positive": top_pos,
                "top_negative": top_neg,
                "contributions": sorted_abs,
            },
            "latency_ms": latency_ms,
            "total_latency_ms": latency_ms,
            "research_vision": None,
        }

    def _record_telemetry(
        self,
        *,
        regime: str,
        latency_ms: float,
        window_return_mean: float,
        window_vol: float,
        raw_feature_map: dict[str, float],
    ) -> None:
        self._request_count += 1
        self._predict_count += 1
        self._label_counts[regime] = self._label_counts.get(regime, 0) + 1
        self._latencies.append(latency_ms)
        self._recent_vols.append(window_vol)
        self._recent_means.append(window_return_mean)

        reasons: list[str] = []
        ref_vol_mean = self._ref.get("window_vol_avg")
        ref_vol_std = self._ref.get("window_vol_std")
        vol_q = self._ref.get("window_vol_quantiles") or {}
        q05, q95 = vol_q.get("q05"), vol_q.get("q95")

        if ref_vol_mean is not None and ref_vol_std is not None and float(ref_vol_std) > 0.0:
            vol_z = (window_vol - float(ref_vol_mean)) / float(ref_vol_std)
            self._latest_vol_z = float(vol_z)
            if abs(vol_z) > 3.0:
                reasons.append(f"window_vol z-score={vol_z:+.2f} exceeds ±3.0")

        if (
            q05 is not None
            and q95 is not None
            and (window_vol < float(q05) or window_vol > float(q95))
        ):
            self._out_of_range_vol_count += 1
            reasons.append(
                f"window_vol={window_vol:.5f} outside training [q05={float(q05):.5f}, q95={float(q95):.5f}]"
            )

        ref_mean_avg = self._ref.get("window_mean_avg")
        ref_mean_std = self._ref.get("window_mean_std")
        if ref_mean_avg is not None and ref_mean_std is not None and float(ref_mean_std) > 0.0:
            mean_z = (window_return_mean - float(ref_mean_avg)) / float(ref_mean_std)
            self._latest_mean_z = float(mean_z)
            if abs(mean_z) > 3.0:
                reasons.append(f"window_return_mean z-score={mean_z:+.2f} exceeds ±3.0")

        tab_ref = self._ref.get("tabular_feature_stats") or {}
        drifted: list[str] = []
        for name, val in raw_feature_map.items():
            f_stats = tab_ref.get(name)
            if isinstance(f_stats, dict) and float(f_stats.get("std", 0.0)) > 1e-12:
                fz = abs((val - float(f_stats["mean"])) / float(f_stats["std"]))
                if fz > 3.0:
                    drifted.append(name)
        if len(drifted) >= 3:
            self._out_of_range_feature_alert_count += 1
            reasons.append(
                f"{len(drifted)} tabular features exceeded ±3.0σ ({', '.join(drifted[:4])})"
            )

        if reasons:
            self._drift_alert_active = True
            self._last_alert_reason = "; ".join(reasons)
        else:
            self._drift_alert_active = False

    def metrics(self) -> dict[str, Any]:
        vol_q = self._ref.get("window_vol_quantiles") or {}
        if self._latencies:
            arr = np.asarray(self._latencies, dtype=np.float64)
            prod_lat = {
                "count": int(arr.size),
                "mean_ms": float(np.mean(arr)),
                "p50_ms": float(np.quantile(arr, 0.50)),
                "p95_ms": float(np.quantile(arr, 0.95)),
                "p99_ms": float(np.quantile(arr, 0.99)),
            }
        else:
            prod_lat = {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}

        return {
            "request_count": self._request_count,
            "predict_count": self._predict_count,
            "vision_gradcam_count": 0,
            "encode_count": 0,
            "error_count": self._error_count,
            "label_distribution": dict(self._label_counts),
            "production_latency": prod_lat,
            "vision_latency": {
                "count": 0,
                "mean_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
            },
            "drift": {
                "reference_window_vol_mean": self._ref.get("window_vol_avg"),
                "reference_window_vol_std": self._ref.get("window_vol_std"),
                "reference_window_vol_q05": vol_q.get("q05"),
                "reference_window_vol_q95": vol_q.get("q95"),
                "recent_window_vol_mean": float(np.mean(self._recent_vols))
                if self._recent_vols
                else None,
                "recent_window_return_mean": (
                    float(np.mean(self._recent_means)) if self._recent_means else None
                ),
                "latest_vol_z_score": self._latest_vol_z,
                "latest_return_mean_z_score": self._latest_mean_z,
                "out_of_range_vol_count": self._out_of_range_vol_count,
                "out_of_range_feature_alert_count": self._out_of_range_feature_alert_count,
                "drift_alert_active": self._drift_alert_active,
                "last_alert_reason": self._last_alert_reason,
            },
        }
