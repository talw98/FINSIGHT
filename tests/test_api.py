"""FastAPI integration tests, drift telemetry tests, and training-serving skew invariants."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.main import create_app
from finsight.data.windowing import chronological_split
from finsight.features.gaf import GAFEncoder
from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models import CIFARResNet18, LogisticRegressionBaseline
from finsight.registry import (
    ModelRegistryLoader,
    save_production_logreg_local,
    save_research_vision_local,
)
from finsight.training.walk_forward import compute_reference_input_stats


def _build_test_loader(tmp_path: Path) -> tuple[ModelRegistryLoader, dict[str, Any]]:
    rng = np.random.default_rng(77)
    windows = rng.normal(0.0004, 0.010, size=(200, 30))
    x_tab = extract_tabular_features(windows)
    y = (x_tab[:, 5] > np.median(x_tab[:, 5])).astype(np.int64)

    logreg = LogisticRegressionBaseline(c_reg=0.5, seed=42).fit(x_tab, y)
    ref_stats = compute_reference_input_stats(windows)
    ref_stats["tabular_feature_stats"] = {
        name: {
            "mean": float(np.mean(x_tab[:, i])),
            "std": float(np.std(x_tab[:, i], ddof=1)),
            "q05": float(np.quantile(x_tab[:, i], 0.05)),
            "q50": float(np.quantile(x_tab[:, i], 0.50)),
            "q95": float(np.quantile(x_tab[:, i], 0.95)),
        }
        for i, name in enumerate(TABULAR_FEATURE_NAMES)
    }

    prod_meta: dict[str, Any] = {
        "role": "production",
        "task": "volatility_regime",
        "num_parameters": logreg.num_parameters,
        "feature_names": list(TABULAR_FEATURE_NAMES),
        "window_length": 30,
        "horizon": 5,
        "decision_threshold": 0.5,
        "volatility_threshold": 0.12,
        "reference_input_stats": ref_stats,
    }
    prod_model_p, prod_meta_p = save_production_logreg_local(
        logreg.pipeline,
        prod_meta,
        model_path=tmp_path / "production_logreg.joblib",
        meta_path=tmp_path / "production_logreg_meta.json",
    )

    torch.manual_seed(77)
    vision_model = CIFARResNet18(
        in_channels=4, num_classes=2, base_channels=16, dropout=0.35
    ).eval()
    vision_meta: dict[str, Any] = {
        "role": "research-vision",
        "task": "volatility_regime",
        "in_channels": 4,
        "base_channels": 16,
        "dropout": 0.35,
        "gaf_mode": "both_shock",
        "input_representation": "log_returns",
        "window_length": 30,
        "horizon": 5,
        "temperature": 2.5,
        "decision_threshold": 0.49,
        "volatility_threshold": 0.12,
        "train_return_mean": float(ref_stats["global_return_mean"]),
        "train_return_std": float(ref_stats["global_return_std"]),
        "reference_input_stats": ref_stats,
    }
    vis_model_p, vis_meta_p = save_research_vision_local(
        vision_model,
        vision_meta,
        model_path=tmp_path / "research_vision_resnet18.pt",
        meta_path=tmp_path / "research_vision_resnet18_meta.json",
    )

    loader = ModelRegistryLoader(
        model_source="local",
        local_production_path=prod_model_p,
        local_production_meta_path=prod_meta_p,
        local_vision_path=vis_model_p,
        local_vision_meta_path=vis_meta_p,
    )
    return loader, vision_meta


def test_api_health_predict_encode_and_drift_metrics(tmp_path: Path) -> None:
    loader, _ = _build_test_loader(tmp_path)
    app = create_app(loader_override=loader, enable_research_vision=True)

    rng = np.random.default_rng(101)
    calm_prices = (100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.009, size=31)))).tolist()
    # Extreme shock payload (~12% daily swings = >10x training std) to trigger drift alerts
    shock_rets = np.array([(-1) ** i * 0.12 for i in range(30)], dtype=np.float64)
    shock_prices = (100.0 * np.exp(np.concatenate([[0.0], np.cumsum(shock_rets)]))).tolist()

    with TestClient(app) as client:
        # 1. GET /health
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["status"] == "ok"
        assert h_data["model_source"] == "local"
        assert h_data["production_alias"] == "production"
        assert h_data["research_vision_enabled"] is True
        assert h_data["research_vision_alias"] == "research-vision"

        # 2. POST /predict (LogReg-only default: include_vision_gradcam=False)
        p_resp = client.post("/predict", json={"prices": calm_prices, "ticker": "SPY"})
        assert p_resp.status_code == 200
        p_data = p_resp.json()
        assert p_data["model_alias"] == "production"
        assert p_data["regime"] in ("LOW_VOL", "HIGH_VOL")
        assert 0.0 <= p_data["probability_high_vol"] <= 1.0
        assert p_data["research_vision"] is None

        # Verify exact white-box additive attribution identity inside API response
        attr = p_data["attributions"]
        reconstructed = attr["intercept"] + sum(c["contribution"] for c in attr["contributions"])
        assert reconstructed == pytest.approx(attr["raw_logit"], abs=1e-9)

        # 3. POST /predict with include_vision_gradcam=True (cleanly separated vision block)
        pv_resp = client.post(
            "/predict",
            json={"prices": calm_prices, "ticker": "SPY", "include_vision_gradcam": True},
        )
        assert pv_resp.status_code == 200
        pv_data = pv_resp.json()
        vis_block = pv_data["research_vision"]
        assert vis_block is not None
        assert vis_block["model_alias"] == "research-vision"
        assert vis_block["gradcam_raw_shape"] == [8, 8]
        assert len(vis_block["gaf_channels_summary"]) == 4
        assert base64.b64decode(vis_block["gradcam_png_base64"]).startswith(b"\x89PNG\r\n\x1a\n")

        # 4. POST /encode (4-ch both_shock)
        e_resp = client.post(
            "/encode",
            json={"prices": calm_prices, "mode": "both_shock", "include_image": True},
        )
        assert e_resp.status_code == 200
        e_data = e_resp.json()
        assert e_data["shape"] == [4, 30, 30]
        assert [c["name"] for c in e_data["channels_summary"]] == [
            "GASF",
            "GADF",
            "Log-Magnitude",
            "Downside Shock",
        ]
        assert base64.b64decode(e_data["gaf_image_base64"]).startswith(b"\x89PNG\r\n\x1a\n")

        # 5. Send extreme shock payload and verify GET /metrics flags live drift
        s_resp = client.post("/predict", json={"prices": shock_prices, "ticker": "SPY"})
        assert s_resp.status_code == 200

        m_resp = client.get("/metrics")
        assert m_resp.status_code == 200
        m_data = m_resp.json()
        assert m_data["predict_count"] == 3
        assert m_data["vision_gradcam_count"] == 1
        assert m_data["encode_count"] == 1
        assert m_data["production_latency"]["count"] == 3
        assert m_data["vision_latency"]["count"] == 1
        assert m_data["drift"]["out_of_range_vol_count"] >= 1
        assert m_data["drift"]["out_of_range_feature_alert_count"] >= 1
        assert m_data["drift"]["drift_alert_active"] is True
        assert m_data["drift"]["latest_vol_z_score"] > 3.0
        assert m_data["drift"]["last_alert_reason"] is not None


def test_api_lean_mode_disables_research_vision_cleanly(tmp_path: Path) -> None:
    """When ENABLE_RESEARCH_VISION=false, @production & /encode work while Grad-CAM returns 503."""
    loader, _ = _build_test_loader(tmp_path)
    app = create_app(loader_override=loader, enable_research_vision=False)
    prices = [100.0 + i * 0.25 for i in range(31)]

    with TestClient(app) as client:
        h_data = client.get("/health").json()
        assert h_data["research_vision_enabled"] is False
        assert h_data["research_vision_model_version"] is None

        # LogReg-only predict works
        assert client.post("/predict", json={"prices": prices}).status_code == 200
        # /encode still works using @production reference stats
        assert (
            client.post("/encode", json={"prices": prices, "include_image": False}).status_code
            == 200
        )
        # Requesting vision Grad-CAM when disabled returns 503 and increments error_count
        resp_503 = client.post("/predict", json={"prices": prices, "include_vision_gradcam": True})
        assert resp_503.status_code == 503
        assert client.get("/metrics").json()["error_count"] == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"prices": [100.0] * 30},  # too short (< 31)
        {"prices": [100.0] * 10 + [0.0] + [100.0] * 20},  # zero price
        {"prices": [100.0] * 10 + [-1.5] + [100.0] * 20},  # negative price
        {"prices": "not-a-list"},  # wrong type
    ],
)
def test_api_rejects_invalid_payloads_with_422(
    tmp_path: Path,
    bad_payload: dict[str, Any],
) -> None:
    loader, _ = _build_test_loader(tmp_path)
    app = create_app(loader_override=loader, enable_research_vision=False)

    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422


def test_training_serving_skew_invariant_across_fastapi(
    tmp_path: Path,
    synthetic_ohlcv_df: pd.DataFrame,
) -> None:
    """Tabular features and 4-ch GAF inside FastAPI must match offline training pipeline exactly."""
    loader, vision_meta = _build_test_loader(tmp_path)
    app = create_app(loader_override=loader, enable_research_vision=True)

    dataset = chronological_split(
        synthetic_ohlcv_df,
        window_length=30,
        horizon=5,
        purge_gap=35,
        input_representation="log_returns",
        task="volatility_regime",
    )
    offline_log_returns = dataset.test.windows[0]  # (30,)
    raw_price_window = dataset.test.raw_price_windows[0]  # (31,)

    # Offline computations
    offline_tab = extract_tabular_features(offline_log_returns)
    offline_gaf = GAFEncoder(
        mode="both_shock",
        input_representation="log_returns",
        dtype="float32",
        scale_mean=float(vision_meta["train_return_mean"]),
        scale_std=float(vision_meta["train_return_std"]),
    ).transform_windows(offline_log_returns)

    with TestClient(app) as client:
        pred_resp = client.post(
            "/predict",
            json={"prices": raw_price_window.tolist(), "include_vision_gradcam": True},
        )
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()

        # 1. Every single one of the 22 tabular features matches offline extraction (< 1e-12)
        served_feat_map = {
            c["name"]: c["raw_value"] for c in pred_data["attributions"]["contributions"]
        }
        for idx, feat_name in enumerate(TABULAR_FEATURE_NAMES):
            assert served_feat_map[feat_name] == pytest.approx(float(offline_tab[idx]), abs=1e-12)

        # 2. Every channel statistic of the 4-ch GAF matches offline GAFEncoder (< 1e-6)
        served_channels = pred_data["research_vision"]["gaf_channels_summary"]
        assert len(served_channels) == 4
        for ch_idx, ch_summary in enumerate(served_channels):
            offline_ch = offline_gaf[ch_idx]
            assert ch_summary["min"] == pytest.approx(float(np.min(offline_ch)), abs=1e-6)
            assert ch_summary["max"] == pytest.approx(float(np.max(offline_ch)), abs=1e-6)
            assert ch_summary["mean"] == pytest.approx(float(np.mean(offline_ch)), abs=1e-6)
            assert ch_summary["std"] == pytest.approx(float(np.std(offline_ch)), abs=1e-6)
