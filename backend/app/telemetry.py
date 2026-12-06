"""Thread-safe runtime telemetry and live input drift detection for FastAPI."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

import numpy as np

from backend.app.schemas import DriftMetricsSchema, LatencySummarySchema, MetricsResponse


def _summarize_latencies(values: deque[float]) -> LatencySummarySchema:
    if not values:
        return LatencySummarySchema(count=0, mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, p99_ms=0.0)
    arr = np.asarray(values, dtype=np.float64)
    return LatencySummarySchema(
        count=int(arr.size),
        mean_ms=float(np.mean(arr)),
        p50_ms=float(np.quantile(arr, 0.50)),
        p95_ms=float(np.quantile(arr, 0.95)),
        p99_ms=float(np.quantile(arr, 0.99)),
    )


class TelemetryTracker:
    """Thread-safe rolling latency, prediction count, and distribution drift tracker."""

    def __init__(
        self,
        reference_input_stats: dict[str, Any] | None = None,
        *,
        window_size: int = 500,
        z_alert_threshold: float = 3.0,
        feature_alert_min_count: int = 3,
    ) -> None:
        self._lock = threading.Lock()
        self._ref = dict(reference_input_stats or {})
        self._z_threshold = float(z_alert_threshold)
        self._feature_alert_min_count = int(feature_alert_min_count)

        self._request_count = 0
        self._predict_count = 0
        self._vision_gradcam_count = 0
        self._encode_count = 0
        self._error_count = 0
        self._label_counts: dict[str, int] = {}

        self._prod_latencies: deque[float] = deque(maxlen=window_size)
        self._vision_latencies: deque[float] = deque(maxlen=window_size)
        self._recent_vols: deque[float] = deque(maxlen=window_size)
        self._recent_means: deque[float] = deque(maxlen=window_size)

        self._latest_vol_z: float | None = None
        self._latest_mean_z: float | None = None
        self._out_of_range_vol_count = 0
        self._out_of_range_feature_alert_count = 0
        self._drift_alert_active = False
        self._last_alert_reason: str | None = None

    def record_prediction(
        self,
        *,
        regime: str,
        prod_latency_ms: float,
        window_return_mean: float,
        window_vol: float,
        raw_feature_map: dict[str, float] | None = None,
        vision_latency_ms: float | None = None,
    ) -> None:
        with self._lock:
            self._request_count += 1
            self._predict_count += 1
            self._label_counts[regime] = self._label_counts.get(regime, 0) + 1
            self._prod_latencies.append(float(prod_latency_ms))
            if vision_latency_ms is not None:
                self._vision_gradcam_count += 1
                self._vision_latencies.append(float(vision_latency_ms))

            self._recent_vols.append(float(window_vol))
            self._recent_means.append(float(window_return_mean))
            self._evaluate_drift_locked(window_return_mean, window_vol, raw_feature_map)

    def record_encode(self) -> None:
        with self._lock:
            self._request_count += 1
            self._encode_count += 1

    def record_error(self) -> None:
        with self._lock:
            self._request_count += 1
            self._error_count += 1

    def _evaluate_drift_locked(
        self,
        window_return_mean: float,
        window_vol: float,
        raw_feature_map: dict[str, float] | None,
    ) -> None:
        reasons: list[str] = []

        ref_vol_mean = self._ref.get("window_vol_avg")
        ref_vol_std = self._ref.get("window_vol_std")
        vol_quantiles = self._ref.get("window_vol_quantiles") or {}
        q05 = vol_quantiles.get("q05")
        q95 = vol_quantiles.get("q95")

        if ref_vol_mean is not None and ref_vol_std is not None and float(ref_vol_std) > 0.0:
            vol_z = (window_vol - float(ref_vol_mean)) / float(ref_vol_std)
            self._latest_vol_z = float(vol_z)
            if abs(vol_z) > self._z_threshold:
                reasons.append(f"window_vol z-score={vol_z:+.2f} exceeds ±{self._z_threshold:.1f}")

        if q05 is not None and q95 is not None:
            if window_vol < float(q05) or window_vol > float(q95):
                self._out_of_range_vol_count += 1
                reasons.append(
                    f"window_vol={window_vol:.5f} outside training [q05={float(q05):.5f}, "
                    f"q95={float(q95):.5f}]"
                )

        ref_mean_avg = self._ref.get("window_mean_avg")
        ref_mean_std = self._ref.get("window_mean_std")
        if ref_mean_avg is not None and ref_mean_std is not None and float(ref_mean_std) > 0.0:
            mean_z = (window_return_mean - float(ref_mean_avg)) / float(ref_mean_std)
            self._latest_mean_z = float(mean_z)
            if abs(mean_z) > self._z_threshold:
                reasons.append(
                    f"window_return_mean z-score={mean_z:+.2f} exceeds ±{self._z_threshold:.1f}"
                )

        tab_ref = self._ref.get("tabular_feature_stats") or {}
        if raw_feature_map and isinstance(tab_ref, dict):
            drifted_features: list[str] = []
            for name, val in raw_feature_map.items():
                f_stats = tab_ref.get(name)
                if not isinstance(f_stats, dict):
                    continue
                f_mean = f_stats.get("mean")
                f_std = f_stats.get("std")
                if f_mean is not None and f_std is not None and float(f_std) > 1e-12:
                    fz = abs((float(val) - float(f_mean)) / float(f_std))
                    if fz > self._z_threshold:
                        drifted_features.append(name)
            if len(drifted_features) >= self._feature_alert_min_count:
                self._out_of_range_feature_alert_count += 1
                preview = ", ".join(drifted_features[:4])
                reasons.append(
                    f"{len(drifted_features)} tabular features exceeded ±{self._z_threshold:.1f}σ "
                    f"({preview})"
                )

        if reasons:
            self._drift_alert_active = True
            self._last_alert_reason = "; ".join(reasons)
        else:
            self._drift_alert_active = False

    def snapshot(self) -> MetricsResponse:
        with self._lock:
            vol_q = self._ref.get("window_vol_quantiles") or {}
            drift = DriftMetricsSchema(
                reference_window_vol_mean=(
                    float(self._ref["window_vol_avg"])
                    if self._ref.get("window_vol_avg") is not None
                    else None
                ),
                reference_window_vol_std=(
                    float(self._ref["window_vol_std"])
                    if self._ref.get("window_vol_std") is not None
                    else None
                ),
                reference_window_vol_q05=(
                    float(vol_q["q05"]) if vol_q.get("q05") is not None else None
                ),
                reference_window_vol_q95=(
                    float(vol_q["q95"]) if vol_q.get("q95") is not None else None
                ),
                recent_window_vol_mean=(
                    float(np.mean(self._recent_vols)) if self._recent_vols else None
                ),
                recent_window_return_mean=(
                    float(np.mean(self._recent_means)) if self._recent_means else None
                ),
                latest_vol_z_score=self._latest_vol_z,
                latest_return_mean_z_score=self._latest_mean_z,
                out_of_range_vol_count=self._out_of_range_vol_count,
                out_of_range_feature_alert_count=self._out_of_range_feature_alert_count,
                drift_alert_active=self._drift_alert_active,
                last_alert_reason=self._last_alert_reason,
            )
            return MetricsResponse(
                request_count=self._request_count,
                predict_count=self._predict_count,
                vision_gradcam_count=self._vision_gradcam_count,
                encode_count=self._encode_count,
                error_count=self._error_count,
                label_distribution=dict(self._label_counts),
                production_latency=_summarize_latencies(self._prod_latencies),
                vision_latency=_summarize_latencies(self._vision_latencies),
                drift=drift,
            )
