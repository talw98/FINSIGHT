"""Pydantic v2 API contracts for the FinSight FastAPI backend."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator

GAFModeLiteral = Literal["gasf", "gadf", "both", "both_mag", "both_shock"]


def _validate_positive_finite_prices(values: list[float]) -> list[float]:
    for idx, price in enumerate(values):
        if not math.isfinite(price) or price <= 0.0:
            raise ValueError(f"prices[{idx}] must be a finite positive number, got {price!r}")
    return values


class PredictRequest(BaseModel):
    """JSON request schema for POST /predict."""

    prices: list[float] = Field(
        ...,
        min_length=31,
        max_length=2000,
        description=(
            "Chronologically ordered adjusted closing prices (oldest to newest). "
            "Must contain at least W + 1 = 31 prices; if longer, the latest 31 prices are used."
        ),
    )
    ticker: str | None = Field(default=None, description="Optional ticker symbol for telemetry.")
    include_vision_gradcam: bool = Field(
        default=False,
        description=(
            "When True and ENABLE_RESEARCH_VISION=true, also runs the companion "
            "@research-vision ResNet-18 model and returns a cleanly separated Grad-CAM block."
        ),
    )
    top_k_features: int = Field(
        default=5,
        ge=1,
        le=22,
        description="Number of top positive and negative white-box feature drivers to return.",
    )

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, values: list[float]) -> list[float]:
        return _validate_positive_finite_prices(values)


class FeatureContributionSchema(BaseModel):
    """Exact single-feature additive log-odds contribution."""

    name: str
    raw_value: float
    scaled_value: float
    coefficient: float
    contribution: float


class LinearAttributionSchema(BaseModel):
    """White-box log-odds decomposition for the @production Logistic Regression model."""

    intercept: float
    raw_logit: float
    probability_positive: float = Field(..., ge=0.0, le=1.0)
    predicted_label: int = Field(..., ge=0, le=1)
    decision_threshold: float = Field(..., gt=0.0, lt=1.0)
    top_positive: list[FeatureContributionSchema]
    top_negative: list[FeatureContributionSchema]
    contributions: list[FeatureContributionSchema]


class GAFChannelSummarySchema(BaseModel):
    """Summary statistics for a single GAF tensor channel."""

    name: str
    min: float
    max: float
    mean: float
    std: float


class ResearchVisionPredictionSchema(BaseModel):
    """Cleanly separated @research-vision ResNet-18 prediction + faithful 8x8 Grad-CAM."""

    model_alias: Literal["research-vision"] = "research-vision"
    model_version: str
    regime: str
    label_id: int = Field(..., ge=0, le=1)
    probability_high_vol: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., gt=0.0, lt=1.0)
    temperature: float = Field(..., gt=0.0)
    gradcam_raw_shape: list[int] | None = None
    gradcam_png_base64: str | None = None
    gaf_channels_summary: list[GAFChannelSummarySchema]
    temporal_orientation: str
    latency_ms: float = Field(..., ge=0.0)


class PredictResponse(BaseModel):
    """JSON response schema for POST /predict."""

    task: Literal["direction", "volatility_regime"]
    model_alias: Literal["production"] = "production"
    model_version: str
    model_source: Literal["local", "mlflow"]
    regime: str
    label_id: int = Field(..., ge=0, le=1)
    probability_high_vol: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., gt=0.0, lt=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    attributions: LinearAttributionSchema
    latency_ms: float = Field(..., ge=0.0)
    total_latency_ms: float = Field(..., ge=0.0)
    research_vision: ResearchVisionPredictionSchema | None = None


class EncodeRequest(BaseModel):
    """JSON request schema for POST /encode."""

    prices: list[float] = Field(
        ...,
        min_length=31,
        max_length=2000,
        description="Chronologically ordered adjusted closing prices (at least W + 1 = 31).",
    )
    mode: GAFModeLiteral = "both_shock"
    include_image: bool = Field(
        default=True,
        description="Whether to return a base64-encoded PNG rendering of all GAF channels.",
    )

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, values: list[float]) -> list[float]:
        return _validate_positive_finite_prices(values)


class EncodeResponse(BaseModel):
    """JSON response schema for POST /encode."""

    mode: GAFModeLiteral
    shape: list[int]
    channels_summary: list[GAFChannelSummarySchema]
    temporal_orientation: str
    gaf_image_base64: str | None = None
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """JSON response schema for GET /health."""

    status: Literal["ok", "degraded"]
    task: Literal["direction", "volatility_regime"]
    model_source: Literal["local", "mlflow"]
    production_alias: str
    production_model_version: str
    research_vision_enabled: bool
    research_vision_alias: str | None = None
    research_vision_model_version: str | None = None


class LatencySummarySchema(BaseModel):
    """Rolling latency percentiles in milliseconds."""

    count: int = Field(..., ge=0)
    mean_ms: float = Field(..., ge=0.0)
    p50_ms: float = Field(..., ge=0.0)
    p95_ms: float = Field(..., ge=0.0)
    p99_ms: float = Field(..., ge=0.0)


class DriftMetricsSchema(BaseModel):
    """Live input distribution drift telemetry against Phase 5 training reference stats."""

    reference_window_vol_mean: float | None = None
    reference_window_vol_std: float | None = None
    reference_window_vol_q05: float | None = None
    reference_window_vol_q95: float | None = None
    recent_window_vol_mean: float | None = None
    recent_window_return_mean: float | None = None
    latest_vol_z_score: float | None = None
    latest_return_mean_z_score: float | None = None
    out_of_range_vol_count: int = Field(default=0, ge=0)
    out_of_range_feature_alert_count: int = Field(default=0, ge=0)
    drift_alert_active: bool = False
    last_alert_reason: str | None = None


class MetricsResponse(BaseModel):
    """JSON response schema for GET /metrics."""

    request_count: int = Field(..., ge=0)
    predict_count: int = Field(..., ge=0)
    vision_gradcam_count: int = Field(..., ge=0)
    encode_count: int = Field(..., ge=0)
    error_count: int = Field(..., ge=0)
    label_distribution: dict[str, int]
    production_latency: LatencySummarySchema
    vision_latency: LatencySummarySchema
    drift: DriftMetricsSchema
