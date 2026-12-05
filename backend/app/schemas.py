"""Pydantic v2 API contracts for the FinSight FastAPI backend."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """JSON request schema for POST /predict."""

    prices: list[float] = Field(
        ...,
        min_length=3,
        description=(
            "Chronologically ordered adjusted closing prices (oldest to newest). "
            "For log_returns GAF with window_length W, provide W + 1 prices."
        ),
    )
    ticker: str | None = Field(default=None, description="Optional ticker symbol for telemetry.")
    include_gradcam: bool = Field(
        default=True,
        description="Whether to compute and return a base64-encoded Grad-CAM PNG overlay.",
    )

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, values: list[float]) -> list[float]:
        for idx, price in enumerate(values):
            if not math.isfinite(price) or price <= 0.0:
                raise ValueError(f"prices[{idx}] must be a finite positive number, got {price!r}")
        return values


class PredictResponse(BaseModel):
    """JSON response schema for POST /predict."""

    task: Literal["direction", "volatility_regime"]
    label: str
    label_id: int = Field(..., ge=0, le=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    latency_ms: float = Field(..., ge=0.0)
    model_version: str
    gradcam_image_base64: str | None = None


class EncodeRequest(BaseModel):
    """JSON request schema for POST /encode."""

    prices: list[float] = Field(..., min_length=3)
    mode: Literal["gasf", "gadf", "both"] = "both"

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, values: list[float]) -> list[float]:
        for idx, price in enumerate(values):
            if not math.isfinite(price) or price <= 0.0:
                raise ValueError(f"prices[{idx}] must be a finite positive number, got {price!r}")
        return values


class EncodeResponse(BaseModel):
    """JSON response schema for POST /encode."""

    shape: list[int]
    mode: Literal["gasf", "gadf", "both"]
    gaf_image_base64: str


class HealthResponse(BaseModel):
    """JSON response schema for GET /health."""

    status: Literal["ok", "degraded"]
    model_source: Literal["local", "mlflow"]
    model_version: str
    task: Literal["direction", "volatility_regime"]
