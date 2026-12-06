"""Dual-alias model registry (MLflow Model Aliases + local artifact fallback)."""

from finsight.registry.loader import (
    ModelRegistryLoader,
    ModelSource,
    ProductionLogRegBundle,
    ResearchVisionBundle,
    class_label_name,
    save_production_logreg_local,
    save_research_vision_local,
)
from finsight.registry.mlflow_utils import (
    register_production_logreg_mlflow,
    register_research_vision_mlflow,
)

__all__ = [
    "ModelRegistryLoader",
    "ModelSource",
    "ProductionLogRegBundle",
    "ResearchVisionBundle",
    "class_label_name",
    "register_production_logreg_mlflow",
    "register_research_vision_mlflow",
    "save_production_logreg_local",
    "save_research_vision_local",
]
