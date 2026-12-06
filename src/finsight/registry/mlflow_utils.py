"""MLflow Model Registry helpers using modern Model Aliases (@production, @research-vision)."""

from __future__ import annotations

import inspect
import os
from typing import Any

import numpy as np
import torch
from sklearn.pipeline import Pipeline
from torch import nn

# Silence informational MLflow agent hint during CLI/test execution
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _log_model_path_kwarg(log_fn: Any, artifact_name: str) -> dict[str, Any]:
    """Use MLflow 3.x ``name=`` when supported, falling back to ``artifact_path=`` for 2.x."""
    sig = inspect.signature(log_fn)
    if "name" in sig.parameters:
        return {"name": artifact_name}
    return {"artifact_path": artifact_name}


def _extract_registered_version(
    client: Any,
    registered_model_name: str,
    model_info: Any,
) -> str:
    """Resolve the newly registered version number cleanly across MLflow 2.x and 3.x."""
    reg_ver = getattr(model_info, "registered_model_version", None)
    if reg_ver is not None:
        return str(reg_ver)
    versions = client.search_model_versions(f"name='{registered_model_name}'")
    if not versions:
        raise RuntimeError(f"No model versions found after registering {registered_model_name!r}")
    latest = max(versions, key=lambda v: int(v.version))
    return str(latest.version)


def register_production_logreg_mlflow(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    *,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "finsight-production",
    registered_model_name: str = "finsight-volatility-logreg",
    alias: str = "production",
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    input_example: np.ndarray | None = None,
) -> tuple[str, str]:
    """Log, register, and alias the @production Logistic Regression pipeline in MLflow.

    Uses modern MLflow Model Aliases (``set_registered_model_alias``) rather than
    deprecated Model Stages.

    Returns:
        Tuple of ``(run_id, model_version)``.
    """
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    with mlflow.start_run(run_name=f"register-{registered_model_name}-{alias}") as run:
        run_id = str(run.info.run_id)
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        if metrics:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        mlflow.log_dict(metadata, "metadata.json")
        mlflow.set_tags(
            {
                "role": alias,
                "model_family": "logistic_regression",
                "task": str(metadata.get("task", "volatility_regime")),
            }
        )

        path_kw = _log_model_path_kwarg(mlflow.sklearn.log_model, "model")
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            registered_model_name=registered_model_name,
            input_example=input_example,
            pip_requirements=["scikit-learn>=1.4", "numpy>=1.26"],
            **path_kw,
        )

    version = _extract_registered_version(client, registered_model_name, model_info)
    client.set_registered_model_alias(registered_model_name, alias, version)
    client.set_model_version_tag(registered_model_name, version, "role", alias)
    client.set_model_version_tag(
        registered_model_name, version, "task", str(metadata.get("task", "volatility_regime"))
    )
    client.set_model_version_tag(registered_model_name, version, "metadata_run_id", run_id)
    return run_id, version


def register_research_vision_mlflow(
    model: nn.Module,
    metadata: dict[str, Any],
    *,
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "finsight-research-vision",
    registered_model_name: str = "finsight-volatility-vision",
    alias: str = "research-vision",
    params: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    input_example: np.ndarray | None = None,
) -> tuple[str, str]:
    """Log, register, and alias the @research-vision CIFAR-ResNet-18 model in MLflow.

    Uses modern MLflow Model Aliases (``set_registered_model_alias``) rather than
    deprecated Model Stages.

    Returns:
        Tuple of ``(run_id, model_version)``.
    """
    import mlflow
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Always log CPU eval model so serving containers on CPU load cleanly
    model_cpu = model.to("cpu").eval()

    with mlflow.start_run(run_name=f"register-{registered_model_name}-{alias}") as run:
        run_id = str(run.info.run_id)
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        if metrics:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        mlflow.log_dict(metadata, "metadata.json")
        mlflow.set_tags(
            {
                "role": alias,
                "model_family": "cifar_resnet18",
                "gaf_mode": str(metadata.get("gaf_mode", "both_shock")),
                "gradcam_layer": "layer4",
                "task": str(metadata.get("task", "volatility_regime")),
            }
        )

        # Use pickle serialization so CIFARResNet18 preserves layer4 & get_gradcam_target_layer()
        path_kw = _log_model_path_kwarg(mlflow.pytorch.log_model, "model")
        pytorch_sig = inspect.signature(mlflow.pytorch.log_model)
        extra_kwargs: dict[str, Any] = {}
        if "serialization_format" in pytorch_sig.parameters:
            extra_kwargs["serialization_format"] = "pickle"

        model_info = mlflow.pytorch.log_model(
            pytorch_model=model_cpu,
            registered_model_name=registered_model_name,
            pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", "numpy>=1.26"],
            **path_kw,
            **extra_kwargs,
        )

    version = _extract_registered_version(client, registered_model_name, model_info)
    client.set_registered_model_alias(registered_model_name, alias, version)
    client.set_model_version_tag(registered_model_name, version, "role", alias)
    client.set_model_version_tag(
        registered_model_name, version, "gaf_mode", str(metadata.get("gaf_mode", "both_shock"))
    )
    client.set_model_version_tag(registered_model_name, version, "metadata_run_id", run_id)
    return run_id, version
