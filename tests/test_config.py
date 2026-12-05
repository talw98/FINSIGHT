"""Tests for configuration validation and Pydantic API schemas."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.app.schemas import PredictRequest
from finsight.config import FinSightConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_default_config() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    assert cfg.task.name == "direction"
    assert cfg.task.window_length == 30
    assert cfg.task.horizon == 5
    assert cfg.split.purge_gap >= cfg.task.window_length + cfg.task.horizon
    assert cfg.gaf.input_representation == "log_returns"
    assert cfg.gaf.mode == "both"
    assert cfg.data.auto_adjust is True


def test_load_volatility_config() -> None:
    cfg = load_config(PROJECT_ROOT / "configs" / "volatility.yaml")
    assert cfg.task.name == "volatility_regime"
    assert cfg.split.strategy == "walk_forward"
    assert cfg.split.purge_gap >= cfg.task.window_length + cfg.task.horizon


def test_config_rejects_insufficient_purge_gap() -> None:
    with pytest.raises(ValidationError, match="purge_gap"):
        FinSightConfig.model_validate(
            {
                "task": {"window_length": 30, "horizon": 5},
                "split": {"purge_gap": 34},
            }
        )


def test_config_rejects_invalid_split_ratios() -> None:
    with pytest.raises(ValidationError, match="must equal 1.0"):
        FinSightConfig.model_validate(
            {
                "split": {
                    "train_ratio": 0.6,
                    "val_ratio": 0.2,
                    "test_ratio": 0.1,
                    "purge_gap": 35,
                }
            }
        )


def test_predict_request_schema_validation() -> None:
    req = PredictRequest(prices=[100.0, 101.5, 102.0], ticker="SPY", include_gradcam=False)
    assert req.include_gradcam is False
    assert len(req.prices) == 3

    with pytest.raises(ValidationError, match="finite positive"):
        PredictRequest(prices=[100.0, -5.0, 102.0])

    with pytest.raises(ValidationError, match="finite positive"):
        PredictRequest(prices=[100.0, float("nan"), 102.0])
