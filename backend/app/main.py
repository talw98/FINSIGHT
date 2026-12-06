"""FinSight FastAPI inference backend with dual-alias lifespan loading and drift telemetry."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import (
    EncodeRequest,
    EncodeResponse,
    GAFChannelSummarySchema,
    HealthResponse,
    LinearAttributionSchema,
    MetricsResponse,
    PredictRequest,
    PredictResponse,
    ResearchVisionPredictionSchema,
)
from backend.app.telemetry import TelemetryTracker
from finsight.config import load_config
from finsight.explainability.gradcam import (
    TEMPORAL_ORIENTATION_NOTE,
    render_gaf_channels_base64,
)
from finsight.features.gaf import GAFEncoder, GAFMode
from finsight.registry import (
    ModelRegistryLoader,
    ModelSource,
    ProductionLogRegBundle,
    ResearchVisionBundle,
)

logger = logging.getLogger("finsight.api")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHANNEL_NAMES_BY_MODE: dict[GAFMode, tuple[str, ...]] = {
    "gasf": ("GASF",),
    "gadf": ("GADF",),
    "both": ("GASF", "GADF"),
    "both_mag": ("GASF", "GADF", "Magnitude"),
    "both_shock": ("GASF", "GADF", "Log-Magnitude", "Downside Shock"),
}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_project_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else PROJECT_ROOT / p


def summarize_gaf_channels(
    gaf_array: np.ndarray,
    mode: GAFMode,
) -> list[GAFChannelSummarySchema]:
    """Compute per-channel min/max/mean/std summary for a (C, W, W) GAF tensor."""
    arr = np.asarray(gaf_array, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (C, W, W) GAF array, got shape {arr.shape}")

    names = CHANNEL_NAMES_BY_MODE.get(mode, tuple(f"Ch {i}" for i in range(arr.shape[0])))
    summaries: list[GAFChannelSummarySchema] = []
    for idx in range(arr.shape[0]):
        ch = arr[idx]
        summaries.append(
            GAFChannelSummarySchema(
                name=names[idx] if idx < len(names) else f"Ch {idx}",
                min=float(np.min(ch)),
                max=float(np.max(ch)),
                mean=float(np.mean(ch)),
                std=float(np.std(ch)),
            )
        )
    return summaries


@dataclass
class AppRuntime:
    """Loaded runtime state stored on ``app.state.runtime``."""

    production_bundle: ProductionLogRegBundle
    vision_bundle: ResearchVisionBundle | None
    research_vision_enabled: bool
    production_alias: str
    vision_alias: str
    telemetry: TelemetryTracker


def _build_default_loader(
    config_path: str | Path | None = None,
    model_source: ModelSource | None = None,
    mlflow_tracking_uri: str | None = None,
) -> tuple[ModelRegistryLoader, str, str]:
    cfg_path_input: str | Path = (
        config_path
        if config_path is not None
        else os.getenv("FINSIGHT_CONFIG", "configs/volatility.yaml")
    )
    cfg_file = _resolve_project_path(cfg_path_input)
    cfg = load_config(cfg_file)
    serving = cfg.serving

    env_source = os.getenv("MODEL_SOURCE")
    resolved_source: ModelSource = (
        model_source
        if model_source is not None
        else (env_source.strip().lower() if env_source else serving.model_source)  # type: ignore[assignment]
    )
    raw_uri = mlflow_tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or serving.mlflow_tracking_uri
    if raw_uri.startswith("sqlite:///") and not raw_uri.startswith("sqlite:////"):
        raw_uri = f"sqlite:///{_resolve_project_path(raw_uri[len('sqlite:///') :])}"

    loader = ModelRegistryLoader(
        model_source=resolved_source,
        mlflow_tracking_uri=raw_uri,
        production_model_name=serving.production_model_name,
        production_model_alias=serving.production_model_alias,
        vision_model_name=serving.vision_model_name,
        vision_model_alias=serving.vision_model_alias,
        local_production_path=_resolve_project_path(serving.local_production_path),
        local_production_meta_path=_resolve_project_path(serving.local_production_meta_path),
        local_vision_path=_resolve_project_path(serving.local_vision_path),
        local_vision_meta_path=_resolve_project_path(serving.local_vision_meta_path),
    )
    return loader, serving.production_model_alias, serving.vision_model_alias


def create_app(
    *,
    config_path: str | Path | None = None,
    model_source: ModelSource | None = None,
    mlflow_tracking_uri: str | None = None,
    enable_research_vision: bool | None = None,
    loader_override: ModelRegistryLoader | None = None,
) -> FastAPI:
    """Create and configure the FinSight FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        vision_flag = (
            enable_research_vision
            if enable_research_vision is not None
            else _parse_bool_env("ENABLE_RESEARCH_VISION", default=True)
        )
        if loader_override is not None:
            loader = loader_override
            prod_alias = loader.production_model_alias
            vis_alias = loader.vision_model_alias
        else:
            loader, prod_alias, vis_alias = _build_default_loader(
                config_path=config_path,
                model_source=model_source,
                mlflow_tracking_uri=mlflow_tracking_uri,
            )

        logger.info(
            "Starting FinSight API (model_source=%s, enable_research_vision=%s)",
            loader.model_source,
            vision_flag,
        )
        prod_bundle = loader.load_production()
        vis_bundle = loader.load_research_vision(device="cpu") if vision_flag else None

        application.state.runtime = AppRuntime(
            production_bundle=prod_bundle,
            vision_bundle=vis_bundle,
            research_vision_enabled=vision_flag,
            production_alias=prod_alias,
            vision_alias=vis_alias,
            telemetry=TelemetryTracker(reference_input_stats=prod_bundle.reference_input_stats),
        )
        logger.info(
            "Loaded @production=%s | @research-vision=%s",
            prod_bundle.model_version,
            vis_bundle.model_version if vis_bundle is not None else "DISABLED",
        )
        yield
        logger.info("Shutting down FinSight API")

    application = FastAPI(
        title="FinSight Volatility & GAF Inference API",
        version="0.1.0",
        description=(
            "Production 23-parameter Logistic Regression volatility regime forecaster "
            "(@production) with optional companion 4-channel GAF ResNet-18 + thread-safe "
            "8x8 Grad-CAM diagnostics (@research-vision)."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_runtime(request: Request) -> AppRuntime:
        runtime: AppRuntime | None = getattr(request.app.state, "runtime", None)
        if runtime is None:
            raise HTTPException(status_code=503, detail="Model runtime is not initialized")
        return runtime

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        runtime = _get_runtime(request)
        prod = runtime.production_bundle
        vis = runtime.vision_bundle
        task_lit: Literal["direction", "volatility_regime"] = (
            "direction" if prod.task == "direction" else "volatility_regime"
        )
        return HealthResponse(
            status="ok",
            task=task_lit,
            model_source=prod.model_source,
            production_alias=runtime.production_alias,
            production_model_version=prod.model_version,
            research_vision_enabled=runtime.research_vision_enabled,
            research_vision_alias=runtime.vision_alias if vis is not None else None,
            research_vision_model_version=vis.model_version if vis is not None else None,
        )

    @application.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        runtime = _get_runtime(request)
        prod = runtime.production_bundle
        required_prices = prod.window_length + 1
        if len(payload.prices) < required_prices:
            runtime.telemetry.record_error()
            raise HTTPException(
                status_code=422,
                detail=f"At least {required_prices} prices are required, got {len(payload.prices)}",
            )

        # Always slice the latest W + 1 chronological closing prices
        window_prices = np.asarray(payload.prices[-required_prices:], dtype=np.float64)

        t_total_start = time.perf_counter()

        # 1. Primary @production Logistic Regression forecast + exact white-box attributions
        t_prod_start = time.perf_counter()
        prod_out = prod.predict_from_prices(window_prices, top_k=payload.top_k_features)
        prod_latency_ms = (time.perf_counter() - t_prod_start) * 1000.0

        # 2. Optional @research-vision ResNet-18 + faithful 8x8 Grad-CAM (cleanly separated)
        vision_schema: ResearchVisionPredictionSchema | None = None
        vision_latency_ms: float | None = None

        if payload.include_vision_gradcam:
            if runtime.vision_bundle is None:
                runtime.telemetry.record_error()
                raise HTTPException(
                    status_code=503,
                    detail="Research vision model is disabled (ENABLE_RESEARCH_VISION=false).",
                )
            t_vis_start = time.perf_counter()
            vis = runtime.vision_bundle
            gaf_np = vis.gaf_encoder.transform_prices(window_prices)
            vis_out = vis.predict_from_prices(
                window_prices,
                include_gradcam=True,
                render_png=True,
            )
            vision_latency_ms = (time.perf_counter() - t_vis_start) * 1000.0

            vis_prob_pos = float(vis_out["probabilities"].get("HIGH_VOL", vis_out["confidence"]))
            vision_schema = ResearchVisionPredictionSchema(
                model_version=str(vis_out["model_version"]),
                regime=str(vis_out["label"]),
                label_id=int(vis_out["label_id"]),
                probability_high_vol=vis_prob_pos,
                threshold=float(vis_out["decision_threshold"]),
                temperature=float(vis_out["temperature"]),
                gradcam_raw_shape=vis_out["gradcam_raw_shape"],
                gradcam_png_base64=vis_out["gradcam_image_base64"],
                gaf_channels_summary=summarize_gaf_channels(gaf_np, vis.gaf_encoder.mode),
                temporal_orientation=str(vis_out["temporal_orientation"]),
                latency_ms=vision_latency_ms,
            )

        total_latency_ms = (time.perf_counter() - t_total_start) * 1000.0

        # 3. Record runtime & drift telemetry
        attr_dict = prod_out["attributions"]
        raw_feature_map = {
            str(item["name"]): float(item["raw_value"]) for item in attr_dict["contributions"]
        }
        win_stats = prod_out["window_stats"]
        runtime.telemetry.record_prediction(
            regime=str(prod_out["label"]),
            prod_latency_ms=prod_latency_ms,
            window_return_mean=float(win_stats["return_mean"]),
            window_vol=float(win_stats["return_vol"]),
            raw_feature_map=raw_feature_map,
            vision_latency_ms=vision_latency_ms,
        )

        task_lit: Literal["direction", "volatility_regime"] = (
            "direction" if prod.task == "direction" else "volatility_regime"
        )
        prob_pos = float(attr_dict["probability_positive"])

        return PredictResponse(
            task=task_lit,
            model_version=str(prod_out["model_version"]),
            model_source=prod.model_source,
            regime=str(prod_out["label"]),
            label_id=int(prod_out["label_id"]),
            probability_high_vol=prob_pos,
            threshold=float(prod_out["decision_threshold"]),
            confidence=float(prod_out["confidence"]),
            probabilities=dict(prod_out["probabilities"]),
            attributions=LinearAttributionSchema.model_validate(attr_dict),
            latency_ms=prod_latency_ms,
            total_latency_ms=total_latency_ms,
            research_vision=vision_schema,
        )

    @application.post("/encode", response_model=EncodeResponse, tags=["features"])
    def encode(payload: EncodeRequest, request: Request) -> EncodeResponse:
        runtime = _get_runtime(request)
        prod = runtime.production_bundle
        required_prices = prod.window_length + 1
        if len(payload.prices) < required_prices:
            runtime.telemetry.record_error()
            raise HTTPException(
                status_code=422,
                detail=f"At least {required_prices} prices are required, got {len(payload.prices)}",
            )

        window_prices = np.asarray(payload.prices[-required_prices:], dtype=np.float64)
        t_start = time.perf_counter()

        if runtime.vision_bundle is not None:
            scale_mean = runtime.vision_bundle.gaf_encoder.scale_mean
            scale_std = runtime.vision_bundle.gaf_encoder.scale_std
        else:
            ref = prod.reference_input_stats
            scale_mean = float(ref.get("global_return_mean", 0.0))
            scale_std = float(ref.get("global_return_std", 1.0))

        encoder = GAFEncoder(
            mode=payload.mode,
            input_representation="log_returns",
            dtype="float32",
            scale_mean=scale_mean,
            scale_std=scale_std,
        )
        gaf_np = encoder.transform_prices(window_prices)
        channels_summary = summarize_gaf_channels(gaf_np, payload.mode)
        img_b64 = (
            render_gaf_channels_base64(
                gaf_np,
                channel_names=CHANNEL_NAMES_BY_MODE.get(payload.mode),
            )
            if payload.include_image
            else None
        )
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        runtime.telemetry.record_encode()

        return EncodeResponse(
            mode=payload.mode,
            shape=list(gaf_np.shape),
            channels_summary=channels_summary,
            temporal_orientation=TEMPORAL_ORIENTATION_NOTE,
            gaf_image_base64=img_b64,
            latency_ms=latency_ms,
        )

    @application.get("/metrics", response_model=MetricsResponse, tags=["system"])
    def metrics(request: Request) -> MetricsResponse:
        runtime = _get_runtime(request)
        return runtime.telemetry.snapshot()

    return application


app = create_app()
