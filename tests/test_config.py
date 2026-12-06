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
    valid_prices = [100.0 + i * 0.5 for i in range(31)]
    req = PredictRequest(prices=valid_prices, ticker="SPY", include_vision_gradcam=False)
    assert req.include_vision_gradcam is False
    assert len(req.prices) == 31

    with pytest.raises(ValidationError):
        PredictRequest(prices=[100.0] * 30)  # shorter than minimum W + 1 = 31

    bad_neg = list(valid_prices)
    bad_neg[5] = -5.0
    with pytest.raises(ValidationError, match="finite positive"):
        PredictRequest(prices=bad_neg)

    bad_nan = list(valid_prices)
    bad_nan[10] = float("nan")
    with pytest.raises(ValidationError, match="finite positive"):
        PredictRequest(prices=bad_nan)
