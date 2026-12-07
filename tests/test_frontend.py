"""Unit tests, architecture separation guards, and Streamlit AppTest headless UI tests."""

from __future__ import annotations

import ast
import base64
import io
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from frontend.api_client import (
    APIConnectionError,
    APIValidationError,
    FinSightAPIClient,
    ResearchVisionDisabledError,
)
from frontend.charts import build_telemetry_latency_chart
from frontend.data_utils import (
    CSVValidationError,
    load_sample_windows,
    parse_uploaded_csv,
    sample_window_to_csv_bytes,
    summarize_top_drivers_text,
)
from frontend.standalone_engine import StandaloneProductionEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def _minimal_png_b64() -> str:
    img = Image.new("RGB", (8, 8), color=(15, 76, 129))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mock_predict_payload(include_vision: bool = False) -> dict[str, Any]:
    png_b64 = _minimal_png_b64()
    contribs = [
        {
            "name": "vol_rms_full",
            "raw_value": 0.0152,
            "scaled_value": 1.15,
            "coefficient": 0.92,
            "contribution": 1.058,
        },
        {
            "name": "downside_vol_full",
            "raw_value": 0.0110,
            "scaled_value": 0.88,
            "coefficient": 0.65,
            "contribution": 0.572,
        },
        {
            "name": "cum_ret_full",
            "raw_value": 0.0250,
            "scaled_value": 0.40,
            "coefficient": -0.50,
            "contribution": -0.200,
        },
    ]
    intercept = -0.10
    raw_logit = intercept + sum(float(c["contribution"]) for c in contribs)
    prob = float(1.0 / (1.0 + 2.718281828459045 ** (-raw_logit)))
    resp: dict[str, Any] = {
        "task": "volatility_regime",
        "model_alias": "production",
        "model_version": "local:production_logreg.joblib",
        "model_source": "local",
        "regime": "HIGH_VOL" if prob >= 0.5 else "LOW_VOL",
        "label_id": 1 if prob >= 0.5 else 0,
        "probability_high_vol": prob,
        "threshold": 0.5,
        "confidence": prob if prob >= 0.5 else 1.0 - prob,
        "probabilities": {"LOW_VOL": 1.0 - prob, "HIGH_VOL": prob},
        "attributions": {
            "intercept": intercept,
            "raw_logit": raw_logit,
            "probability_positive": prob,
            "predicted_label": 1 if prob >= 0.5 else 0,
            "decision_threshold": 0.5,
            "top_positive": contribs[:2],
            "top_negative": [contribs[2]],
            "contributions": contribs,
        },
        "latency_ms": 0.95,
        "total_latency_ms": 1.05 if not include_vision else 98.4,
        "research_vision": None,
    }
    if include_vision:
        resp["research_vision"] = {
            "model_alias": "research-vision",
            "model_version": "local:research_vision_resnet18.pt",
            "regime": "HIGH_VOL",
            "label_id": 1,
            "probability_high_vol": 0.72,
            "threshold": 0.49,
            "temperature": 2.67,
            "gradcam_raw_shape": [8, 8],
            "gradcam_png_base64": png_b64,
            "gaf_channels_summary": [
                {"name": "GASF", "min": -1.0, "max": 1.0, "mean": 0.05, "std": 0.51},
                {"name": "GADF", "min": -1.0, "max": 1.0, "mean": 0.0, "std": 0.44},
                {"name": "Log-Magnitude", "min": 0.0, "max": 1.9, "mean": 0.62, "std": 0.35},
                {"name": "Downside Shock", "min": 0.0, "max": 1.7, "mean": 0.31, "std": 0.29},
            ],
            "temporal_orientation": "Top-left (0, 0) = oldest; bottom-right (29, 29) = most recent.",
            "latency_ms": 97.2,
        }
    return resp


def _mock_encode_payload() -> dict[str, Any]:
    return {
        "mode": "both_shock",
        "shape": [4, 30, 30],
        "channels_summary": [
            {"name": "GASF", "min": -1.0, "max": 1.0, "mean": 0.05, "std": 0.51},
            {"name": "GADF", "min": -1.0, "max": 1.0, "mean": 0.0, "std": 0.44},
            {"name": "Log-Magnitude", "min": 0.0, "max": 1.9, "mean": 0.62, "std": 0.35},
            {"name": "Downside Shock", "min": 0.0, "max": 1.7, "mean": 0.31, "std": 0.29},
        ],
        "temporal_orientation": "Top-left (0, 0) = oldest; bottom-right (29, 29) = most recent.",
        "gaf_image_base64": _minimal_png_b64(),
        "latency_ms": 62.5,
    }


def _mock_metrics_payload() -> dict[str, Any]:
    return {
        "request_count": 4,
        "predict_count": 3,
        "vision_gradcam_count": 1,
        "encode_count": 1,
        "error_count": 0,
        "label_distribution": {"LOW_VOL": 2, "HIGH_VOL": 1},
        "production_latency": {
            "count": 3,
            "mean_ms": 0.96,
            "p50_ms": 0.95,
            "p95_ms": 1.02,
            "p99_ms": 1.05,
        },
        "vision_latency": {
            "count": 1,
            "mean_ms": 97.2,
            "p50_ms": 97.2,
            "p95_ms": 97.2,
            "p99_ms": 97.2,
        },
        "drift": {
            "reference_window_vol_mean": 0.00956,
            "reference_window_vol_std": 0.00577,
            "reference_window_vol_q05": 0.00409,
            "reference_window_vol_q95": 0.01830,
            "recent_window_vol_mean": 0.01020,
            "recent_window_return_mean": 0.00050,
            "latest_vol_z_score": 0.11,
            "latest_return_mean_z_score": 0.02,
            "out_of_range_vol_count": 0,
            "out_of_range_feature_alert_count": 0,
            "drift_alert_active": False,
            "last_alert_reason": None,
        },
    }


def test_frontend_has_strict_http_separation_no_ml_imports() -> None:
    """Guard: frontend/ must never import torch, sklearn, lightgbm, mlflow, or finsight."""
    forbidden = {"torch", "sklearn", "lightgbm", "mlflow", "finsight"}
    for py_file in FRONTEND_DIR.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in forbidden, f"{py_file.name} imports forbidden {top_mod}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_mod = node.module.split(".")[0]
                assert top_mod not in forbidden, f"{py_file.name} imports forbidden {top_mod}"


def test_bundled_sample_windows_integrity_and_csv_roundtrip() -> None:
    samples = load_sample_windows()
    assert len(samples) == 4
    ids = {s.id for s in samples}
    assert ids == {"calm_bull", "covid_crash", "bear_2022", "latest"}

    for sample in samples:
        assert len(sample.prices) == 31
        assert len(sample.dates) == 31
        assert all(p > 0.0 for p in sample.prices)

        csv_bytes = sample_window_to_csv_bytes(sample)
        parsed = parse_uploaded_csv(csv_bytes)
        assert parsed.source_column == "Close"
        assert len(parsed.used_window_prices) == 31
        assert parsed.used_window_prices[0] == pytest.approx(sample.prices[0])
        assert parsed.used_window_prices[-1] == pytest.approx(sample.prices[-1])


@pytest.mark.parametrize("col_name", ["Adj Close", "Close", "close", "price"])
def test_parse_uploaded_csv_supports_alternate_columns_and_strips_nans(col_name: str) -> None:
    rows = ["Date," + col_name]
    for i in range(35):
        rows.append(f"2024-01-{i + 1:02d},{100.0 + i * 0.5:.2f}")
    rows.insert(5, "2024-01-99,NaN")
    rows.insert(10, "2024-01-98,")
    csv_text = "\n".join(rows)

    parsed = parse_uploaded_csv(csv_text)
    assert parsed.source_column == col_name
    assert parsed.dropped_na_rows == 2
    assert len(parsed.prices) == 35
    assert len(parsed.used_window_prices) == 31
    assert parsed.used_window_prices[-1] == pytest.approx(100.0 + 34 * 0.5)


@pytest.mark.parametrize(
    ("csv_text", "match_pattern"),
    [
        ("", "empty"),
        ("Date,Open,High\n2024-01-01,100,101\n", "Could not find a price column"),
        (
            "Date,Close\n" + "\n".join(f"2024-01-{i + 1:02d},{100 + i}" for i in range(25)),
            "at least 31",
        ),
        (
            "Date,Close\n"
            + "\n".join(f"2024-01-{i + 1:02d},{-5.0 if i == 4 else 100 + i}" for i in range(31)),
            "non-positive",
        ),
        (
            "Date,Close\n"
            + "\n".join(f"2024-01-{i + 1:02d},{0.0 if i == 2 else 100 + i}" for i in range(31)),
            "non-positive",
        ),
        (
            "Date,Close\n"
            + "\n".join(f"2024-01-{i + 1:02d},{'inf' if i == 3 else 100 + i}" for i in range(31)),
            "infinite",
        ),
    ],
)
def test_parse_uploaded_csv_validation_errors(csv_text: str, match_pattern: str) -> None:
    with pytest.raises(CSVValidationError, match=match_pattern):
        parse_uploaded_csv(csv_text)


def test_summarize_top_drivers_text_for_both_regimes() -> None:
    payload = _mock_predict_payload()
    hv_text = summarize_top_drivers_text(payload["attributions"], "HIGH_VOL")
    lv_text = summarize_top_drivers_text(payload["attributions"], "LOW_VOL")
    assert "HIGH_VOL" in hv_text
    assert "LOW_VOL" in lv_text


def test_api_client_mocked_responses_and_errors() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model_source": "local"})
        if request.url.path == "/predict":
            return httpx.Response(200, json=_mock_predict_payload())
        if request.url.path == "/encode":
            return httpx.Response(200, json=_mock_encode_payload())
        if request.url.path == "/metrics":
            return httpx.Response(200, json=_mock_metrics_payload())
        return httpx.Response(404, json={"detail": "not found"})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    api = FinSightAPIClient("http://test-api", client=http_client)
    assert api.health()["status"] == "ok"
    assert api.predict([100.0] * 31)["model_alias"] == "production"
    assert api.encode([100.0] * 31)["shape"] == [4, 30, 30]
    assert api.metrics()["request_count"] == 4

    # 422 validation error
    client_422 = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                422, json={"detail": [{"msg": "List should have at least 31 items"}]}
            )
        )
    )
    with pytest.raises(APIValidationError, match="31 items"):
        FinSightAPIClient("http://test-api", client=client_422).predict([100.0] * 10)

    # 503 Research Vision disabled
    client_503 = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                503,
                json={
                    "detail": "Research vision model is disabled (ENABLE_RESEARCH_VISION=false)."
                },
            )
        )
    )
    with pytest.raises(ResearchVisionDisabledError, match="ENABLE_RESEARCH_VISION=false"):
        FinSightAPIClient("http://test-api", client=client_503).predict(
            [100.0] * 31, include_vision_gradcam=True
        )

    # Connection error
    def _raise_conn(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client_conn = httpx.Client(transport=httpx.MockTransport(_raise_conn))
    with pytest.raises(APIConnectionError, match="Unable to reach"):
        FinSightAPIClient("http://test-api", client=client_conn).health()


def test_telemetry_latency_chart_hides_vision_series_when_zero_calls() -> None:
    prod_lat = {"count": 5, "p50_ms": 0.95, "p95_ms": 1.05, "p99_ms": 1.12}
    empty_vis = {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}

    fig_prod_only = build_telemetry_latency_chart(prod_lat, empty_vis)
    assert len(fig_prod_only.data) == 1
    assert fig_prod_only.data[0].name == "@production LogReg"

    active_vis = {"count": 2, "p50_ms": 98.0, "p95_ms": 105.0, "p99_ms": 110.0}
    fig_both = build_telemetry_latency_chart(prod_lat, active_vis)
    assert len(fig_both.data) == 2


def test_streamlit_apptest_production_and_telemetry_tabs() -> None:
    """Headless AppTest verifies the focused 2-tab Production + Telemetry UI renders cleanly."""
    health_ok = {
        "status": "ok",
        "task": "volatility_regime",
        "model_source": "local",
        "production_alias": "production",
        "production_model_version": "local:production_logreg.joblib",
        "research_vision_enabled": False,
        "research_vision_alias": None,
        "research_vision_model_version": None,
    }

    with (
        patch.object(FinSightAPIClient, "health", return_value=health_ok),
        patch.object(FinSightAPIClient, "predict", return_value=_mock_predict_payload(False)),
        patch.object(FinSightAPIClient, "metrics", return_value=_mock_metrics_payload()),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / "app.py"), default_timeout=15)
        at.run()
        assert not at.exception, f"App raised exception on initial load: {at.exception}"
        assert len(at.tabs) == 2
        assert [t.label for t in at.tabs] == [
            "Production Volatility Forecast",
            "Live Telemetry & Drift Monitor",
        ]
        # Verify KPI card labels are concise and non-truncating
        metric_labels = {m.label for m in at.metric}
        assert {"Predicted Regime", "High-Vol Prob.", "Active Model", "Latency"}.issubset(
            metric_labels
        )
        # Switch sidebar input mode to Upload Custom CSV (first option at top of sidebar)
        at.sidebar.radio[0].set_value("Upload Custom CSV").run()
        assert not at.exception, f"App raised exception in CSV upload mode: {at.exception}"


def test_standalone_engine_predictions_drift_and_parity() -> None:
    """Verify StandaloneProductionEngine exact additive math, shock drift alerts, and sklearn parity."""
    engine = StandaloneProductionEngine()
    assert engine.health()["model_source"] == "standalone"

    samples = load_sample_windows()
    for sample in samples:
        res = engine.predict(list(sample.prices), ticker=sample.ticker)
        assert res["model_alias"] == "production"
        assert res["regime"] in ("LOW_VOL", "HIGH_VOL")
        attr = res["attributions"]
        reconstructed = attr["intercept"] + sum(c["contribution"] for c in attr["contributions"])
        assert reconstructed == pytest.approx(attr["raw_logit"], abs=1e-10)
        assert len(attr["contributions"]) == 22

    # COVID crash window must trigger out-of-range volatility drift counters
    m = engine.metrics()
    assert m["predict_count"] == 4
    assert m["drift"]["out_of_range_vol_count"] >= 1

    # When local Phase 5 sklearn artifact exists, assert bit-for-bit numerical parity (< 1e-10)
    local_joblib = PROJECT_ROOT / "models" / "production_logreg.joblib"
    local_meta = PROJECT_ROOT / "models" / "production_logreg_meta.json"
    if local_joblib.is_file() and local_meta.is_file():
        from finsight.registry import ModelRegistryLoader

        prod_bundle = ModelRegistryLoader(
            model_source="local",
            local_production_path=local_joblib,
            local_production_meta_path=local_meta,
        ).load_production()
        for sample in samples:
            standalone_res = engine.predict(list(sample.prices), ticker=sample.ticker)
            sklearn_res = prod_bundle.predict_from_prices(list(sample.prices))
            assert standalone_res["regime"] == sklearn_res["label"]
            assert standalone_res["probability_high_vol"] == pytest.approx(
                sklearn_res["probabilities"]["HIGH_VOL"], abs=1e-10
            )
            assert standalone_res["attributions"]["raw_logit"] == pytest.approx(
                sklearn_res["attributions"]["raw_logit"], abs=1e-10
            )


def test_streamlit_apptest_unreachable_backend_falls_back_to_standalone() -> None:
    """When FastAPI is offline/unset (Streamlit Cloud), app falls back seamlessly to standalone mode."""
    with patch.object(
        FinSightAPIClient,
        "health",
        side_effect=APIConnectionError("Connection refused"),
    ):
        at = AppTest.from_file(str(FRONTEND_DIR / "app.py"), default_timeout=15)
        at.run()
        assert not at.exception, f"Standalone fallback raised exception: {at.exception}"
        assert len(at.tabs) == 2
        info_texts = [el.value for el in at.sidebar.info]
        assert any("Standalone Cloud Mode" in txt for txt in info_texts)
        metric_labels = {m.label for m in at.metric}
        assert {"Predicted Regime", "High-Vol Prob.", "Active Model", "Latency"}.issubset(
            metric_labels
        )
