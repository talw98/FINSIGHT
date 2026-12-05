"""Training, evaluation metrics, and backtest utilities."""

from finsight.training.metrics import (
    EvaluationReport,
    compute_backtest_sharpe,
    evaluate_predictions,
)
from finsight.training.trainer import (
    TrainConfig,
    TrainingResult,
    predict_proba_pytorch,
    resolve_device,
    set_seed,
    train_pytorch_classifier,
)

__all__ = [
    "EvaluationReport",
    "TrainConfig",
    "TrainingResult",
    "compute_backtest_sharpe",
    "evaluate_predictions",
    "predict_proba_pytorch",
    "resolve_device",
    "set_seed",
    "train_pytorch_classifier",
]
