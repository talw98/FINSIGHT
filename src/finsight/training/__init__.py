"""Training, evaluation metrics, walk-forward validation, and backtest utilities."""

from finsight.training.calibration import (
    CalibrationParams,
    apply_temperature_scaling,
    fit_temperature_and_threshold,
)
from finsight.training.metrics import (
    EvaluationReport,
    compute_backtest_sharpe,
    evaluate_predictions,
)
from finsight.training.significance import (
    BlockBootstrapResult,
    DeLongResult,
    paired_block_bootstrap,
    paired_delong_test,
)
from finsight.training.trainer import (
    HybridTrainingResult,
    TrainConfig,
    TrainingResult,
    predict_logits_hybrid,
    predict_logits_pytorch,
    predict_proba_pytorch,
    resolve_device,
    set_seed,
    train_hybrid_classifier,
    train_pytorch_classifier,
)
from finsight.training.walk_forward import (
    FoldMetricSummary,
    aggregate_fold_reports,
    compute_reference_input_stats,
    split_train_for_early_stopping,
)

__all__ = [
    "BlockBootstrapResult",
    "CalibrationParams",
    "DeLongResult",
    "EvaluationReport",
    "FoldMetricSummary",
    "HybridTrainingResult",
    "TrainConfig",
    "TrainingResult",
    "aggregate_fold_reports",
    "apply_temperature_scaling",
    "compute_backtest_sharpe",
    "compute_reference_input_stats",
    "evaluate_predictions",
    "fit_temperature_and_threshold",
    "paired_block_bootstrap",
    "paired_delong_test",
    "predict_logits_hybrid",
    "predict_logits_pytorch",
    "predict_proba_pytorch",
    "resolve_device",
    "set_seed",
    "split_train_for_early_stopping",
    "train_hybrid_classifier",
    "train_pytorch_classifier",
]
