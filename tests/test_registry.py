"""Round-trip tests for MODEL_SOURCE=local|mlflow dual-alias registry & loader."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pytest
import torch
from mlflow.tracking import MlflowClient

from finsight.config import load_config
from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models import CIFARResNet18, LogisticRegressionBaseline
from finsight.registry import (
    ModelRegistryLoader,
    register_production_logreg_mlflow,
    register_research_vision_mlflow,
    save_production_logreg_local,
    save_research_vision_local,
)
from finsight.training.walk_forward import compute_reference_input_stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_models() -> tuple[
    LogisticRegressionBaseline,
    dict[str, object],
    CIFARResNet18,
    dict[str, object],
    np.ndarray,
]:
    rng = np.random.default_rng(99)
    windows = rng.normal(0.0003, 0.011, size=(100, 30))
    x_tab = extract_tabular_features(windows)
    y = (x_tab[:, 5] > np.median(x_tab[:, 5])).astype(np.int64)

    logreg = LogisticRegressionBaseline(c_reg=0.5, seed=42).fit(x_tab, y)
    ref_stats = compute_reference_input_stats(windows)
    prod_meta: dict[str, object] = {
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

    torch.manual_seed(99)
    vision_model = CIFARResNet18(
        in_channels=4, num_classes=2, base_channels=16, dropout=0.35
    ).eval()
    vision_meta: dict[str, object] = {
        "role": "research-vision",
        "task": "volatility_regime",
        "in_channels": 4,
        "base_channels": 16,
        "dropout": 0.35,
        "gaf_mode": "both_shock",
        "input_representation": "log_returns",
        "window_length": 30,
        "horizon": 5,
        "temperature": 2.4,
        "decision_threshold": 0.49,
        "volatility_threshold": 0.12,
        "train_return_mean": float(ref_stats["global_return_mean"]),
        "train_return_std": float(ref_stats["global_return_std"]),
        "reference_input_stats": ref_stats,
    }

    sample_prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, size=31)))
    return logreg, prod_meta, vision_model, vision_meta, sample_prices


def test_local_and_mlflow_alias_roundtrip_parity(tmp_path: Path) -> None:
    """Register @production and @research-vision in local & MLflow and verify exact parity."""
    logreg, prod_meta, vision_model, vision_meta, sample_prices = _make_sample_models()

    # 1. Save local artifacts
    prod_model_p, prod_meta_p = save_production_logreg_local(
        logreg.pipeline,
        prod_meta,
        model_path=tmp_path / "production_logreg.joblib",
        meta_path=tmp_path / "production_logreg_meta.json",
    )
    vis_model_p, vis_meta_p = save_research_vision_local(
        vision_model,
        vision_meta,
        model_path=tmp_path / "research_vision_resnet18.pt",
        meta_path=tmp_path / "research_vision_resnet18_meta.json",
    )

    # 2. Register both in an isolated SQLite MLflow registry with modern aliases
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_test.db'}"
    _, prod_ver = register_production_logreg_mlflow(
        logreg.pipeline,
        prod_meta,
        tracking_uri=tracking_uri,
        experiment_name="test-prod-exp",
        registered_model_name="finsight-test-logreg",
        alias="production",
        params={"c_reg": 0.5},
        metrics={"pooled_auc": 0.824},
    )
    _, vis_ver = register_research_vision_mlflow(
        vision_model,
        vision_meta,
        tracking_uri=tracking_uri,
        experiment_name="test-vision-exp",
        registered_model_name="finsight-test-vision",
        alias="research-vision",
        params={"gaf_mode": "both_shock"},
        metrics={"wf_auc": 0.797},
    )

    # Verify MLflow aliases resolve cleanly (no deprecated stages)
    client = MlflowClient(tracking_uri=tracking_uri)
    mv_prod = client.get_model_version_by_alias("finsight-test-logreg", "production")
    mv_vis = client.get_model_version_by_alias("finsight-test-vision", "research-vision")
    assert str(mv_prod.version) == prod_ver
    assert str(mv_vis.version) == vis_ver

    # 3. Load from local vs MLflow and verify exact numerical parity
    local_loader = ModelRegistryLoader(
        model_source="local",
        local_production_path=prod_model_p,
        local_production_meta_path=prod_meta_p,
        local_vision_path=vis_model_p,
        local_vision_meta_path=vis_meta_p,
    )
    mlflow_loader = ModelRegistryLoader(
        model_source="mlflow",
        mlflow_tracking_uri=tracking_uri,
        production_model_name="finsight-test-logreg",
        production_model_alias="production",
        vision_model_name="finsight-test-vision",
        vision_model_alias="research-vision",
    )

    prod_local = local_loader.load_production()
    prod_mlflow = mlflow_loader.load_production()
    assert prod_local.model_source == "local"
    assert prod_mlflow.model_source == "mlflow"
    assert "@production:v" in prod_mlflow.model_version

    pred_prod_local = prod_local.predict_from_prices(sample_prices, top_k=3)
    pred_prod_mlflow = prod_mlflow.predict_from_prices(sample_prices, top_k=3)
    assert pred_prod_local["label"] == pred_prod_mlflow["label"]
    assert pred_prod_local["probabilities"]["HIGH_VOL"] == pytest.approx(
        pred_prod_mlflow["probabilities"]["HIGH_VOL"], abs=1e-10
    )
    assert pred_prod_local["attributions"]["raw_logit"] == pytest.approx(
        pred_prod_mlflow["attributions"]["raw_logit"], abs=1e-10
    )

    vis_local = local_loader.load_research_vision()
    vis_mlflow = mlflow_loader.load_research_vision()
    assert vis_local.model_source == "local"
    assert vis_mlflow.model_source == "mlflow"
    assert "@research-vision:v" in vis_mlflow.model_version

    pred_vis_local = vis_local.predict_from_prices(
        sample_prices, include_gradcam=True, render_png=True
    )
    pred_vis_mlflow = vis_mlflow.predict_from_prices(
        sample_prices, include_gradcam=True, render_png=False
    )
    assert pred_vis_local["label"] == pred_vis_mlflow["label"]
    assert pred_vis_local["gradcam_raw_shape"] == [8, 8]
    assert pred_vis_local["probabilities"]["HIGH_VOL"] == pytest.approx(
        pred_vis_mlflow["probabilities"]["HIGH_VOL"], abs=1e-6
    )
    np.testing.assert_allclose(
        pred_vis_local["gradcam_heatmap"],
        pred_vis_mlflow["gradcam_heatmap"],
        rtol=1e-5,
        atol=1e-5,
    )
    assert pred_vis_local["gradcam_image_base64"] is not None
    assert base64.b64decode(pred_vis_local["gradcam_image_base64"]).startswith(b"\x89PNG\r\n\x1a\n")

    # Verify include_gradcam=False skips Grad-CAM cleanly while matching prediction
    pred_vis_no_cam = vis_local.predict_from_prices(sample_prices, include_gradcam=False)
    assert pred_vis_no_cam["gradcam_heatmap"] is None
    assert pred_vis_no_cam["gradcam_image_base64"] is None
    assert pred_vis_no_cam["probabilities"]["HIGH_VOL"] == pytest.approx(
        pred_vis_local["probabilities"]["HIGH_VOL"], abs=1e-6
    )


def test_loader_from_config_and_invalid_source() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "volatility.yaml")
    loader = ModelRegistryLoader.from_config(cfg)
    assert loader.model_source == "local"
    assert loader.production_model_alias == "production"
    assert loader.vision_model_alias == "research-vision"

    with pytest.raises(ValueError, match="Unsupported MODEL_SOURCE"):
        ModelRegistryLoader(model_source="invalid")  # type: ignore[arg-type]
