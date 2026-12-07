"""Focused tests for Streamlit Community Cloud standalone fallback, weights schema, and UI flows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import APIConnectionError, FinSightAPIClient
from frontend.data_utils import load_sample_windows, sample_window_to_csv_bytes
from frontend.standalone_engine import DEFAULT_WEIGHTS_PATH, StandaloneProductionEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


class _FakeUploadedFile:
    """Minimal UploadedFile stub matching Streamlit's ``file_uploader`` return interface."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


# ---------------------------------------------------------------------------
# 1. Weights JSON schema & StandaloneProductionEngine edge cases
# ---------------------------------------------------------------------------


def test_production_weights_json_schema_and_invariants() -> None:
    """Verify committed 23-param weights JSON is well-formed, finite, and internally consistent."""
    assert DEFAULT_WEIGHTS_PATH.is_file()
    raw: dict[str, Any] = json.loads(DEFAULT_WEIGHTS_PATH.read_text(encoding="utf-8"))

    required_keys = {
        "model_label",
        "model_version",
        "task",
        "window_length",
        "horizon",
        "decision_threshold",
        "num_parameters",
        "feature_names",
        "scaler_mean",
        "scaler_scale",
        "coefficients",
        "intercept",
        "reference_input_stats",
    }
    assert required_keys.issubset(raw.keys())
    assert raw["task"] == "volatility_regime"
    assert int(raw["window_length"]) == 30
    assert int(raw["horizon"]) == 5
    assert 0.0 < float(raw["decision_threshold"]) < 1.0

    names = raw["feature_names"]
    means = np.asarray(raw["scaler_mean"], dtype=np.float64)
    scales = np.asarray(raw["scaler_scale"], dtype=np.float64)
    coefs = np.asarray(raw["coefficients"], dtype=np.float64)
    intercept = float(raw["intercept"])

    assert len(names) == 22
    assert means.shape == (22,)
    assert scales.shape == (22,)
    assert coefs.shape == (22,)
    assert int(raw["num_parameters"]) == len(names) + 1 == 23

    assert np.all(np.isfinite(means))
    assert np.all(np.isfinite(scales)) and np.all(scales > 0.0)
    assert np.all(np.isfinite(coefs))
    assert np.isfinite(intercept)

    ref = raw["reference_input_stats"]
    vol_q = ref["window_vol_quantiles"]
    q_vals = [float(vol_q[k]) for k in ("q05", "q25", "q50", "q75", "q95")]
    assert q_vals == sorted(q_vals)
    assert float(ref["window_vol_std"]) > 0.0
    tab_stats = ref["tabular_feature_stats"]
    assert set(names).issubset(tab_stats.keys())


def test_standalone_engine_missing_weights_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        StandaloneProductionEngine(weights_path=tmp_path / "missing.json")


def test_standalone_engine_flat_window_and_long_window_slicing() -> None:
    """Flat constant prices produce finite calibrated outputs; >31 prices slice latest 31."""
    engine = StandaloneProductionEngine()

    # Flat constant window: all log-returns are 0.0 (tests division-by-zero guards)
    flat_prices = [100.0] * 31
    flat_res = engine.predict(flat_prices, ticker="FLAT", top_k_features=4)
    assert flat_res["regime"] in ("LOW_VOL", "HIGH_VOL")
    assert 0.0 <= flat_res["probability_high_vol"] <= 1.0
    assert flat_res["probabilities"]["LOW_VOL"] + flat_res["probabilities"]["HIGH_VOL"] == (
        pytest.approx(1.0, abs=1e-12)
    )
    assert flat_res["confidence"] == pytest.approx(
        max(flat_res["probabilities"].values()), abs=1e-12
    )

    attr = flat_res["attributions"]
    assert len(attr["contributions"]) == 22
    assert all(np.isfinite(c["contribution"]) for c in attr["contributions"])
    assert len(attr["top_positive"]) <= 4
    assert len(attr["top_negative"]) <= 4
    assert all(c["contribution"] > 0.0 for c in attr["top_positive"])
    assert all(c["contribution"] < 0.0 for c in attr["top_negative"])
    reconstructed = attr["intercept"] + sum(c["contribution"] for c in attr["contributions"])
    assert reconstructed == pytest.approx(attr["raw_logit"], abs=1e-10)
    assert float(1.0 / (1.0 + np.exp(-attr["raw_logit"]))) == pytest.approx(
        flat_res["probability_high_vol"], abs=1e-10
    )

    # Longer 60-price series must produce identical output to its trailing 31 prices
    rng = np.random.default_rng(314)
    long_prices = (100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.010, size=60)))).tolist()
    res_long = engine.predict(long_prices, ticker="LONG")
    res_tail = engine.predict(long_prices[-31:], ticker="LONG")
    assert res_long["regime"] == res_tail["regime"]
    assert res_long["probability_high_vol"] == pytest.approx(
        res_tail["probability_high_vol"], abs=1e-12
    )
    assert res_long["attributions"]["raw_logit"] == pytest.approx(
        res_tail["attributions"]["raw_logit"], abs=1e-12
    )


@pytest.mark.parametrize(
    ("bad_prices", "match"),
    [
        ([100.0] * 30, "At least 31"),
        ([100.0] * 10 + [0.0] + [100.0] * 20, "strictly positive"),
        ([100.0] * 10 + [-2.5] + [100.0] * 20, "strictly positive"),
        ([100.0] * 5 + [float("nan")] + [100.0] * 25, "strictly positive"),
        ([100.0] * 5 + [float("inf")] + [100.0] * 25, "strictly positive"),
    ],
)
def test_standalone_engine_rejects_invalid_inputs_and_tracks_errors(
    bad_prices: list[float],
    match: str,
) -> None:
    engine = StandaloneProductionEngine()
    with pytest.raises(ValueError, match=match):
        engine.predict(bad_prices)

    m = engine.metrics()
    assert m["request_count"] == 1
    assert m["predict_count"] == 0
    assert m["error_count"] == 1


def test_standalone_engine_drift_lifecycle_and_latency_percentiles() -> None:
    """Verify nominal -> shock alert -> recovery drift lifecycle and rolling telemetry."""
    engine = StandaloneProductionEngine()
    m0 = engine.metrics()
    assert m0["request_count"] == 0
    assert m0["drift"]["drift_alert_active"] is False
    assert m0["drift"]["latest_vol_z_score"] is None
    assert m0["production_latency"]["count"] == 0

    samples = {s.id: s for s in load_sample_windows()}
    latest_prices = list(samples["latest"].prices)

    # 1. Nominal late-2025 window (~11.2% ann vol, near training median) -> no drift alert
    engine.predict(latest_prices, ticker="SPY")
    m1 = engine.metrics()
    assert m1["predict_count"] == 1
    assert m1["drift"]["drift_alert_active"] is False
    assert m1["drift"]["out_of_range_vol_count"] == 0
    assert abs(float(m1["drift"]["latest_vol_z_score"])) < 3.0

    # 2. Extreme +/-12% daily shock -> triggers vol z-score, [q05, q95], and multi-feature alerts
    shock_rets = np.array([(-1) ** i * 0.12 for i in range(30)], dtype=np.float64)
    shock_prices = (100.0 * np.exp(np.concatenate([[0.0], np.cumsum(shock_rets)]))).tolist()
    shock_res = engine.predict(shock_prices, ticker="SHOCK")
    assert shock_res["regime"] == "HIGH_VOL"

    m2 = engine.metrics()
    assert m2["predict_count"] == 2
    assert m2["drift"]["drift_alert_active"] is True
    assert float(m2["drift"]["latest_vol_z_score"]) > 3.0
    assert m2["drift"]["out_of_range_vol_count"] == 1
    assert m2["drift"]["out_of_range_feature_alert_count"] == 1
    assert m2["drift"]["last_alert_reason"] is not None

    # 3. Returning to nominal window clears active alert while preserving cumulative counters
    engine.predict(latest_prices, ticker="SPY")
    m3 = engine.metrics()
    assert m3["predict_count"] == 3
    assert m3["drift"]["drift_alert_active"] is False
    assert m3["drift"]["out_of_range_vol_count"] == 1
    lat = m3["production_latency"]
    assert lat["count"] == 3
    assert 0.0 <= lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]


# ---------------------------------------------------------------------------
# 2. Streamlit AppTest interactive standalone-mode flows
# ---------------------------------------------------------------------------


def test_apptest_standalone_switching_samples_updates_forecast_and_telemetry() -> None:
    """In standalone mode (offline backend), switching SPY regimes updates forecast & drift."""
    with patch.object(
        FinSightAPIClient,
        "health",
        side_effect=APIConnectionError("Connection refused"),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / "app.py"), default_timeout=20)
        at.run()
        assert not at.exception, f"Initial standalone load failed: {at.exception}"
        assert len(at.tabs) == 2

        # Initial selection is Calm Bull Regime (2017) -> LOW_VOL, 1 prediction recorded
        metrics_by_label = {m.label: m.value for m in at.metric}
        assert metrics_by_label["Predicted Regime"] == "LOW_VOL"
        assert metrics_by_label["Predictions"] == "1"

        # Switch dropdown to 2020 COVID Crash -> flips to HIGH_VOL, 2 predictions, drift alert active
        at.sidebar.selectbox[0].set_value("2020 COVID Crash").run()
        assert not at.exception, f"Switching to COVID Crash failed: {at.exception}"
        metrics_covid = {m.label: m.value for m in at.metric}
        assert metrics_covid["Predicted Regime"] == "HIGH_VOL"
        assert metrics_covid["Predictions"] == "2"
        warning_texts = [w.value for w in at.warning]
        assert any("Drift Alert Active" in txt for txt in warning_texts)

        # Click Refresh Telemetry button -> zero exceptions, same prediction count
        at.button(key="refresh_telemetry_btn").click().run()
        assert not at.exception, f"Refresh Telemetry click failed: {at.exception}"
        metrics_refreshed = {m.label: m.value for m in at.metric}
        assert metrics_refreshed["Predictions"] == "2"


def test_apptest_standalone_csv_upload_valid_and_invalid() -> None:
    """Verify CSV upload flow in standalone mode for both valid and invalid CSV files."""
    samples = {s.id: s for s in load_sample_windows()}
    valid_csv_bytes = sample_window_to_csv_bytes(samples["bear_2022"])
    # Prepend a NaN row and rename Close -> Adj Close to exercise full parser path
    valid_csv_text = valid_csv_bytes.decode("utf-8").replace("Close", "Adj Close", 1)
    lines = valid_csv_text.splitlines()
    lines.insert(1, "2022-04-20,NaN")
    valid_upload = _FakeUploadedFile("spy_bear_test.csv", "\n".join(lines).encode("utf-8"))

    # 1. Valid CSV upload renders forecast & updates telemetry cleanly
    with (
        patch.object(
            FinSightAPIClient,
            "health",
            side_effect=APIConnectionError("Connection refused"),
        ),
        patch("streamlit.sidebar.file_uploader", return_value=valid_upload),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / "app.py"), default_timeout=20)
        at.run()
        at.sidebar.radio[0].set_value("Upload Custom CSV").run()
        assert not at.exception, f"Valid CSV upload raised exception: {at.exception}"
        success_texts = [s.value for s in at.sidebar.success]
        assert any("Parsed `Adj Close`" in txt for txt in success_texts)
        metrics_by_label = {m.label: m.value for m in at.metric}
        assert metrics_by_label["Predicted Regime"] == "HIGH_VOL"
        assert int(metrics_by_label["Predictions"].replace(",", "")) >= 2

    # 2. Invalid short CSV (< 31 rows) surfaces actionable sidebar error without crashing
    short_csv = "Date,Close\n" + "\n".join(f"2024-01-{i + 1:02d},{100 + i}" for i in range(15))
    invalid_upload = _FakeUploadedFile("too_short.csv", short_csv.encode("utf-8"))

    with (
        patch.object(
            FinSightAPIClient,
            "health",
            side_effect=APIConnectionError("Connection refused"),
        ),
        patch("streamlit.sidebar.file_uploader", return_value=invalid_upload),
    ):
        at_bad = AppTest.from_file(str(FRONTEND_DIR / "app.py"), default_timeout=20)
        at_bad.run()
        at_bad.sidebar.radio[0].set_value("Upload Custom CSV").run()
        assert not at_bad.exception, f"Invalid CSV upload raised exception: {at_bad.exception}"
        err_texts = [e.value for e in at_bad.sidebar.error]
        assert any("at least 31" in txt for txt in err_texts)
