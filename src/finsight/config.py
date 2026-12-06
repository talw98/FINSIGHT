"""Pydantic configuration models and YAML loader for FinSight."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class ProjectConfig(BaseModel):
    name: str = "finsight"
    seed: int = Field(default=42, ge=0)


class DataConfig(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: ["SPY"], min_length=1)
    start_date: str = "2010-01-01"
    end_date: str = "2025-12-31"
    interval: str = "1d"
    auto_adjust: bool = True
    cache_dir: str = "data/raw"
    processed_dir: str = "data/processed"

    @field_validator("tickers")
    @classmethod
    def validate_tickers(cls, value: list[str]) -> list[str]:
        cleaned = [t.strip().upper() for t in value if t.strip()]
        if not cleaned:
            raise ValueError("tickers must contain at least one non-empty symbol")
        return cleaned


class TaskConfig(BaseModel):
    name: Literal["direction", "volatility_regime"] = "direction"
    window_length: int = Field(default=30, ge=2)
    horizon: int = Field(default=5, ge=1)
    stride: int = Field(default=1, ge=1)
    return_threshold: float = Field(default=0.0, ge=0.0)
    drop_neutral_zone: bool = False
    volatility_quantile: float = Field(default=0.5, gt=0.0, lt=1.0)


class SplitConfig(BaseModel):
    strategy: Literal["chronological", "walk_forward"] = "chronological"
    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    purge_gap: int = Field(default=35, ge=1)
    walk_forward_mode: Literal["expanding", "rolling"] = "expanding"
    n_folds: int = Field(default=5, ge=1)
    min_train_days: int = Field(default=756, ge=20)
    val_days: int = Field(default=126, ge=10)
    step_days: int = Field(default=126, ge=1)

    @model_validator(mode="after")
    def validate_ratios(self) -> SplitConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total:.6f}"
            )
        return self


class GAFConfig(BaseModel):
    input_representation: Literal["log_returns", "prices"] = "log_returns"
    mode: Literal["gasf", "gadf", "both", "both_mag", "both_shock"] = "both"
    eps: float = Field(default=1e-12, gt=0.0)
    dtype: Literal["float32", "float64"] = "float32"


class ServingConfig(BaseModel):
    model_source: Literal["local", "mlflow"] = "local"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    # Primary @production model (23-param Logistic Regression)
    production_model_name: str = "finsight-volatility-logreg"
    production_model_alias: str = "production"
    local_production_path: str = "models/production_logreg.joblib"
    local_production_meta_path: str = "models/production_logreg_meta.json"
    # Companion @research-vision model (4-ch CIFAR-ResNet-18 + Grad-CAM)
    vision_model_name: str = "finsight-volatility-vision"
    vision_model_alias: str = "research-vision"
    local_vision_path: str = "models/research_vision_resnet18.pt"
    local_vision_meta_path: str = "models/research_vision_resnet18_meta.json"
    # Legacy single-model keys retained for backward compatibility
    mlflow_model_name: str = "finsight-volatility-logreg"
    mlflow_model_alias: str = "production"
    local_model_path: str = "models/production_logreg.joblib"


class FinSightConfig(BaseModel):
    """Top-level validated configuration for FinSight."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    task: TaskConfig = Field(default_factory=TaskConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    gaf: GAFConfig = Field(default_factory=GAFConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)

    @model_validator(mode="after")
    def validate_purge_gap_invariant(self) -> FinSightConfig:
        min_purge = self.task.window_length + self.task.horizon
        if self.split.purge_gap < min_purge:
            raise ValueError(
                f"Mandatory purge_gap must be >= window_length + horizon "
                f"({self.task.window_length} + {self.task.horizon} = {min_purge}), "
                f"got {self.split.purge_gap}"
            )
        return self


def load_config(path: str | Path) -> FinSightConfig:
    """Load and validate a FinSight YAML configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return FinSightConfig.model_validate(raw)
