"""Dual-alias model loader supporting MODEL_SOURCE=local|mlflow for @production and @research-vision."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import torch
from sklearn.pipeline import Pipeline

from finsight.config import FinSightConfig
from finsight.explainability.attributions import (
    LinearAttributionResult,
    compute_logistic_attributions,
)
from finsight.explainability.gradcam import (
    TEMPORAL_ORIENTATION_NOTE,
    ThreadSafeGradCAM,
    render_gradcam_overlay_base64,
)
from finsight.features.gaf import GAFEncoder, GAFMode, InputRepresentation, prices_to_log_returns
from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models.resnet import CIFARResNet18

ModelSource = Literal["local", "mlflow"]

TASK_CLASS_LABELS: dict[str, tuple[str, str]] = {
    "direction": ("DOWN", "UP"),
    "volatility_regime": ("LOW_VOL", "HIGH_VOL"),
}


def class_label_name(task: str, label_id: int) -> str:
    labels = TASK_CLASS_LABELS.get(task, ("CLASS_0", "CLASS_1"))
    return labels[1] if label_id == 1 else labels[0]


def save_production_logreg_local(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    *,
    model_path: str | Path = "models/production_logreg.joblib",
    meta_path: str | Path = "models/production_logreg_meta.json",
) -> tuple[Path, Path]:
    """Save the @production Logistic Regression pipeline + metadata locally."""
    m_path = Path(model_path)
    j_path = Path(meta_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, m_path)
    j_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return m_path, j_path


def save_research_vision_local(
    model: CIFARResNet18,
    metadata: dict[str, Any],
    *,
    model_path: str | Path = "models/research_vision_resnet18.pt",
    meta_path: str | Path = "models/research_vision_resnet18_meta.json",
) -> tuple[Path, Path]:
    """Save the @research-vision CIFAR-ResNet-18 checkpoint + metadata locally."""
    m_path = Path(model_path)
    j_path = Path(meta_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    j_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        **metadata,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, m_path)
    j_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return m_path, j_path


@dataclass(frozen=True)
class ProductionLogRegBundle:
    """Loaded @production Logistic Regression bundle with exact white-box attribution support."""

    pipeline: Pipeline
    feature_names: tuple[str, ...]
    task: str
    window_length: int
    horizon: int
    decision_threshold: float
    volatility_threshold: float | None
    reference_input_stats: dict[str, Any]
    model_version: str
    model_source: ModelSource
    metadata: dict[str, Any]

    def predict_from_prices(
        self,
        prices: np.ndarray | list[float],
        *,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run exact white-box @production prediction from a raw chronological price window."""
        arr = np.asarray(prices, dtype=np.float64)
        expected_len = self.window_length + 1
        if arr.ndim != 1 or arr.shape[0] != expected_len:
            raise ValueError(
                f"Expected 1D price window of length {expected_len} "
                f"(W+1 for W={self.window_length} log-returns), got shape {arr.shape}"
            )

        log_returns = prices_to_log_returns(arr)
        x_tab = extract_tabular_features(log_returns)
        attribution: LinearAttributionResult = compute_logistic_attributions(
            self.pipeline,
            x_tab,
            feature_names=self.feature_names,
            decision_threshold=self.decision_threshold,
            top_k=top_k,
        )

        prob_pos = attribution.probability_positive
        prob_neg = 1.0 - prob_pos
        label_id = attribution.predicted_label
        pos_name = class_label_name(self.task, 1)
        neg_name = class_label_name(self.task, 0)

        return {
            "task": self.task,
            "model_alias": "production",
            "model_version": self.model_version,
            "model_source": self.model_source,
            "label": class_label_name(self.task, label_id),
            "label_id": label_id,
            "confidence": float(prob_pos if label_id == 1 else prob_neg),
            "probabilities": {neg_name: float(prob_neg), pos_name: float(prob_pos)},
            "decision_threshold": self.decision_threshold,
            "attributions": attribution.to_dict(),
            "window_stats": {
                "return_mean": float(np.mean(log_returns)),
                "return_vol": float(np.std(log_returns, ddof=1)),
            },
        }


@dataclass(frozen=True)
class ResearchVisionBundle:
    """Loaded @research-vision CIFAR-ResNet-18 bundle with thread-safe 8x8 Grad-CAM."""

    model: CIFARResNet18
    gaf_encoder: GAFEncoder
    gradcam: ThreadSafeGradCAM
    task: str
    window_length: int
    horizon: int
    temperature: float
    decision_threshold: float
    volatility_threshold: float | None
    reference_input_stats: dict[str, Any]
    model_version: str
    model_source: ModelSource
    metadata: dict[str, Any]

    def predict_from_prices(
        self,
        prices: np.ndarray | list[float],
        *,
        include_gradcam: bool = True,
        render_png: bool = True,
    ) -> dict[str, Any]:
        """Run @research-vision prediction + optional faithful Grad-CAM strictly on this model."""
        arr = np.asarray(prices, dtype=np.float64)
        expected_len = (
            self.window_length + 1
            if self.gaf_encoder.input_representation == "log_returns"
            else self.window_length
        )
        if arr.ndim != 1 or arr.shape[0] != expected_len:
            raise ValueError(
                f"Expected 1D price window of length {expected_len}, got shape {arr.shape}"
            )

        gaf_np = self.gaf_encoder.transform_prices(arr)  # (C, W, W)
        x_tensor = torch.from_numpy(gaf_np).unsqueeze(0)  # (1, C, W, W)

        pos_name = class_label_name(self.task, 1)
        neg_name = class_label_name(self.task, 0)

        if include_gradcam:
            cam_res = self.gradcam.compute(x_tensor)
            prob_pos = cam_res.probability_positive
            prob_neg = 1.0 - prob_pos
            label_id = cam_res.predicted_class
            overlay_b64 = (
                render_gradcam_overlay_base64(
                    gaf_np,
                    cam_res.heatmap,
                    base_channel=0,
                    title=(
                        f"ResNet-18 ({class_label_name(self.task, label_id)}, "
                        f"P={prob_pos:.2f}, T={self.temperature:.2f})"
                    ),
                )
                if render_png
                else None
            )
            return {
                "task": self.task,
                "model_alias": "research-vision",
                "model_version": self.model_version,
                "model_source": self.model_source,
                "label": class_label_name(self.task, label_id),
                "label_id": label_id,
                "confidence": float(prob_pos if label_id == 1 else prob_neg),
                "probabilities": {neg_name: float(prob_neg), pos_name: float(prob_pos)},
                "temperature": self.temperature,
                "decision_threshold": self.decision_threshold,
                "gaf_shape": list(gaf_np.shape),
                "gradcam_raw_shape": list(cam_res.raw_cam_8x8.shape),
                "gradcam_heatmap": cam_res.heatmap,
                "gradcam_image_base64": overlay_b64,
                "temporal_orientation": TEMPORAL_ORIENTATION_NOTE,
            }

        pred = self.gradcam.predict_only(x_tensor)
        prob_pos = float(pred["probability_positive"])
        prob_neg = 1.0 - prob_pos
        label_id = int(pred["predicted_class"])
        return {
            "task": self.task,
            "model_alias": "research-vision",
            "model_version": self.model_version,
            "model_source": self.model_source,
            "label": class_label_name(self.task, label_id),
            "label_id": label_id,
            "confidence": float(prob_pos if label_id == 1 else prob_neg),
            "probabilities": {neg_name: float(prob_neg), pos_name: float(prob_pos)},
            "temperature": self.temperature,
            "decision_threshold": self.decision_threshold,
            "gaf_shape": list(gaf_np.shape),
            "gradcam_raw_shape": None,
            "gradcam_heatmap": None,
            "gradcam_image_base64": None,
            "temporal_orientation": TEMPORAL_ORIENTATION_NOTE,
        }


def _build_vision_bundle_from_parts(
    model: CIFARResNet18,
    metadata: dict[str, Any],
    *,
    model_version: str,
    model_source: ModelSource,
    device: str = "cpu",
) -> ResearchVisionBundle:
    model_eval = model.to(device).eval()
    gaf_mode: GAFMode = metadata.get("gaf_mode", "both_shock")
    input_repr: InputRepresentation = metadata.get("input_representation", "log_returns")
    temperature = float(metadata.get("temperature", 1.0))
    decision_threshold = float(metadata.get("decision_threshold", 0.5))

    encoder = GAFEncoder(
        mode=gaf_mode,
        input_representation=input_repr,
        dtype="float32",
        scale_mean=float(metadata.get("train_return_mean", 0.0)),
        scale_std=float(metadata.get("train_return_std", 1.0)),
    )
    gradcam = ThreadSafeGradCAM(
        model_eval,
        temperature=temperature,
        decision_threshold=decision_threshold,
    )
    vol_thresh_raw = metadata.get("volatility_threshold")
    return ResearchVisionBundle(
        model=model_eval,
        gaf_encoder=encoder,
        gradcam=gradcam,
        task=str(metadata.get("task", "volatility_regime")),
        window_length=int(metadata.get("window_length", 30)),
        horizon=int(metadata.get("horizon", 5)),
        temperature=temperature,
        decision_threshold=decision_threshold,
        volatility_threshold=float(vol_thresh_raw) if vol_thresh_raw is not None else None,
        reference_input_stats=dict(metadata.get("reference_input_stats", {})),
        model_version=model_version,
        model_source=model_source,
        metadata=metadata,
    )


class ModelRegistryLoader:
    """Loads @production (Logistic Regression) and @research-vision (ResNet-18) from local or MLflow."""

    def __init__(
        self,
        *,
        model_source: ModelSource | None = None,
        mlflow_tracking_uri: str | None = None,
        production_model_name: str = "finsight-volatility-logreg",
        production_model_alias: str = "production",
        vision_model_name: str = "finsight-volatility-vision",
        vision_model_alias: str = "research-vision",
        local_production_path: str | Path = "models/production_logreg.joblib",
        local_production_meta_path: str | Path = "models/production_logreg_meta.json",
        local_vision_path: str | Path = "models/research_vision_resnet18.pt",
        local_vision_meta_path: str | Path = "models/research_vision_resnet18_meta.json",
    ) -> None:
        env_source = os.getenv("MODEL_SOURCE", "local").strip().lower()
        resolved_source = model_source if model_source is not None else env_source
        if resolved_source not in ("local", "mlflow"):
            raise ValueError(
                f"Unsupported MODEL_SOURCE={resolved_source!r}. Expected 'local' or 'mlflow'."
            )
        self.model_source: ModelSource = resolved_source  # type: ignore[assignment]
        self.mlflow_tracking_uri: str = (
            mlflow_tracking_uri
            if mlflow_tracking_uri is not None
            else os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        )
        self.production_model_name = production_model_name
        self.production_model_alias = production_model_alias
        self.vision_model_name = vision_model_name
        self.vision_model_alias = vision_model_alias
        self.local_production_path = Path(local_production_path)
        self.local_production_meta_path = Path(local_production_meta_path)
        self.local_vision_path = Path(local_vision_path)
        self.local_vision_meta_path = Path(local_vision_meta_path)

    @classmethod
    def from_config(
        cls,
        cfg: FinSightConfig,
        *,
        model_source_override: ModelSource | None = None,
        mlflow_tracking_uri_override: str | None = None,
    ) -> ModelRegistryLoader:
        serving = cfg.serving
        return cls(
            model_source=model_source_override or serving.model_source,
            mlflow_tracking_uri=mlflow_tracking_uri_override or serving.mlflow_tracking_uri,
            production_model_name=serving.production_model_name,
            production_model_alias=serving.production_model_alias,
            vision_model_name=serving.vision_model_name,
            vision_model_alias=serving.vision_model_alias,
            local_production_path=serving.local_production_path,
            local_production_meta_path=serving.local_production_meta_path,
            local_vision_path=serving.local_vision_path,
            local_vision_meta_path=serving.local_vision_meta_path,
        )

    def load_production(self) -> ProductionLogRegBundle:
        """Load the @production 23-param Logistic Regression pipeline."""
        if self.model_source == "local":
            return self._load_production_local()
        return self._load_production_mlflow()

    def load_research_vision(self, device: str = "cpu") -> ResearchVisionBundle:
        """Load the @research-vision 4-ch CIFAR-ResNet-18 model + thread-safe Grad-CAM."""
        if self.model_source == "local":
            return self._load_vision_local(device=device)
        return self._load_vision_mlflow(device=device)

    def _load_production_local(self) -> ProductionLogRegBundle:
        if not self.local_production_path.is_file():
            raise FileNotFoundError(
                f"Local @production model not found: {self.local_production_path}"
            )
        if not self.local_production_meta_path.is_file():
            raise FileNotFoundError(
                f"Local @production metadata not found: {self.local_production_meta_path}"
            )

        pipeline = joblib.load(self.local_production_path)
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Expected sklearn Pipeline, got {type(pipeline).__name__}")
        metadata: dict[str, Any] = json.loads(
            self.local_production_meta_path.read_text(encoding="utf-8")
        )
        return self._build_production_bundle(
            pipeline=pipeline,
            metadata=metadata,
            model_version=f"local:{self.local_production_path.name}",
            model_source="local",
        )

    def _load_production_mlflow(self) -> ProductionLogRegBundle:
        import mlflow
        import mlflow.sklearn
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=self.mlflow_tracking_uri)

        mv = client.get_model_version_by_alias(
            self.production_model_name, self.production_model_alias
        )
        model_uri = f"models:/{self.production_model_name}@{self.production_model_alias}"
        pipeline = mlflow.sklearn.load_model(model_uri)
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"Expected sklearn Pipeline from MLflow, got {type(pipeline).__name__}")

        metadata = self._download_mlflow_metadata(client, mv)
        version_str = (
            f"mlflow:{self.production_model_name}@{self.production_model_alias}:v{mv.version}"
        )
        return self._build_production_bundle(
            pipeline=pipeline,
            metadata=metadata,
            model_version=version_str,
            model_source="mlflow",
        )

    def _load_vision_local(self, *, device: str = "cpu") -> ResearchVisionBundle:
        ckpt_path = self.local_vision_path
        if not ckpt_path.is_file():
            fallback = ckpt_path.parent / "production_model.pt"
            if fallback.is_file():
                ckpt_path = fallback
            else:
                raise FileNotFoundError(
                    f"Local @research-vision checkpoint not found: {self.local_vision_path}"
                )

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise ValueError(f"Invalid vision checkpoint format at {ckpt_path}")

        if self.local_vision_meta_path.is_file():
            metadata: dict[str, Any] = json.loads(
                self.local_vision_meta_path.read_text(encoding="utf-8")
            )
        else:
            metadata = {k: v for k, v in ckpt.items() if k != "state_dict"}

        model = CIFARResNet18(
            in_channels=int(metadata.get("in_channels", 4)),
            num_classes=2,
            base_channels=int(metadata.get("base_channels", 16)),
            dropout=float(metadata.get("dropout", 0.35)),
        )
        model.load_state_dict(ckpt["state_dict"])
        return _build_vision_bundle_from_parts(
            model=model,
            metadata=metadata,
            model_version=f"local:{ckpt_path.name}",
            model_source="local",
            device=device,
        )

    def _load_vision_mlflow(self, *, device: str = "cpu") -> ResearchVisionBundle:
        import mlflow
        import mlflow.pytorch
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        client = MlflowClient(tracking_uri=self.mlflow_tracking_uri)

        mv = client.get_model_version_by_alias(self.vision_model_name, self.vision_model_alias)
        model_uri = f"models:/{self.vision_model_name}@{self.vision_model_alias}"
        loaded_model = mlflow.pytorch.load_model(model_uri, map_location=device)
        if not isinstance(loaded_model, CIFARResNet18):
            raise TypeError(
                f"Expected CIFARResNet18 from MLflow, got {type(loaded_model).__name__}"
            )

        metadata = self._download_mlflow_metadata(client, mv)
        version_str = f"mlflow:{self.vision_model_name}@{self.vision_model_alias}:v{mv.version}"
        return _build_vision_bundle_from_parts(
            model=loaded_model,
            metadata=metadata,
            model_version=version_str,
            model_source="mlflow",
            device=device,
        )

    @staticmethod
    def _download_mlflow_metadata(client: Any, mv: Any) -> dict[str, Any]:
        tags = getattr(mv, "tags", None) or {}
        run_id = tags.get("metadata_run_id") or getattr(mv, "run_id", None)
        if not run_id:
            raise RuntimeError(
                f"MLflow model version {mv.name} v{mv.version} has no run_id/metadata_run_id"
            )
        local_meta = client.download_artifacts(str(run_id), "metadata.json")
        return dict(json.loads(Path(local_meta).read_text(encoding="utf-8")))

    @staticmethod
    def _build_production_bundle(
        *,
        pipeline: Pipeline,
        metadata: dict[str, Any],
        model_version: str,
        model_source: ModelSource,
    ) -> ProductionLogRegBundle:
        feature_names = tuple(metadata.get("feature_names", TABULAR_FEATURE_NAMES))
        vol_thresh_raw = metadata.get("volatility_threshold")
        return ProductionLogRegBundle(
            pipeline=pipeline,
            feature_names=feature_names,
            task=str(metadata.get("task", "volatility_regime")),
            window_length=int(metadata.get("window_length", 30)),
            horizon=int(metadata.get("horizon", 5)),
            decision_threshold=float(metadata.get("decision_threshold", 0.5)),
            volatility_threshold=float(vol_thresh_raw) if vol_thresh_raw is not None else None,
            reference_input_stats=dict(metadata.get("reference_input_stats", {})),
            model_version=model_version,
            model_source=model_source,
            metadata=metadata,
        )
