"""Classification calibration metrics and net-of-cost non-overlapping backtest Sharpe."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

TaskName = Literal["direction", "volatility_regime"]
TRADING_DAYS_PER_YEAR = 252.0


@dataclass(frozen=True)
class EvaluationReport:
    """Comprehensive out-of-sample evaluation metrics for one model."""

    roc_auc: float
    f1: float
    accuracy: float
    brier_score: float
    positive_pred_rate: float
    net_sharpe: float
    buy_and_hold_sharpe: float
    num_trades: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def compute_backtest_sharpe(
    prob_positive: np.ndarray,
    forward_returns: np.ndarray,
    *,
    task: TaskName = "direction",
    horizon: int = 5,
    threshold: float = 0.5,
    cost_bps: float = 10.0,
) -> tuple[float, float, int]:
    """Compute annualized net-of-cost Sharpe over non-overlapping H-day rebalance periods.

    Strategy rule:
    - ``task == "direction"``: Long asset (position = 1) when ``prob_positive >= threshold``,
      else cash (position = 0).
    - ``task == "volatility_regime"``: Risk-off volatility overlay — stay long (position = 1)
      when predicted Low volatility (``prob_positive < threshold``), move to cash (position = 0)
      when predicted High volatility (``prob_positive >= threshold``).

    Returns:
        Tuple of ``(strategy_net_sharpe, buy_and_hold_sharpe, num_trades)``.
    """
    probs = np.asarray(prob_positive, dtype=np.float64)
    rets = np.asarray(forward_returns, dtype=np.float64)
    if probs.shape != rets.shape or probs.ndim != 1:
        raise ValueError(
            f"prob_positive {probs.shape} and forward_returns {rets.shape} must be matching 1D arrays"
        )
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")

    # Sample non-overlapping H-day rebalance periods to prevent overlapping Sharpe inflation
    step_probs = probs[::horizon]
    step_rets = rets[::horizon]
    if step_rets.shape[0] < 2:
        return 0.0, 0.0, 0

    if task == "direction":
        positions = (step_probs >= threshold).astype(np.float64)
    else:
        positions = (step_probs < threshold).astype(np.float64)

    # Transaction cost charged on position changes (entry/exit)
    prev_positions = np.concatenate([[0.0], positions[:-1]])
    turnover = np.abs(positions - prev_positions)
    num_trades = int(np.sum(turnover > 0.0))

    cost_rate = cost_bps / 10_000.0
    net_period_returns = positions * step_rets - cost_rate * turnover

    periods_per_year = TRADING_DAYS_PER_YEAR / float(horizon)
    ann_factor = float(np.sqrt(periods_per_year))

    strat_std = float(np.std(net_period_returns, ddof=1))
    strat_sharpe = (
        float(np.mean(net_period_returns) / strat_std * ann_factor) if strat_std > 1e-12 else 0.0
    )

    bh_std = float(np.std(step_rets, ddof=1))
    bh_sharpe = float(np.mean(step_rets) / bh_std * ann_factor) if bh_std > 1e-12 else 0.0

    return strat_sharpe, bh_sharpe, num_trades


def evaluate_predictions(
    y_true: np.ndarray,
    prob_positive: np.ndarray,
    forward_returns: np.ndarray,
    *,
    task: TaskName = "direction",
    horizon: int = 5,
    threshold: float = 0.5,
    cost_bps: float = 10.0,
) -> EvaluationReport:
    """Compute ROC-AUC, F1, Accuracy, Brier score, and net-of-cost backtest Sharpe."""
    y = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(prob_positive, dtype=np.float64), 0.0, 1.0)
    preds = (probs >= threshold).astype(np.int64)

    unique_classes = np.unique(y)
    auc = float(roc_auc_score(y, probs)) if unique_classes.size == 2 else 0.5
    f1 = float(f1_score(y, preds, zero_division=0))
    acc = float(accuracy_score(y, preds))
    brier = float(brier_score_loss(y, probs))
    pos_rate = float(np.mean(preds))

    net_sharpe, bh_sharpe, num_trades = compute_backtest_sharpe(
        probs,
        forward_returns,
        task=task,
        horizon=horizon,
        threshold=threshold,
        cost_bps=cost_bps,
    )

    return EvaluationReport(
        roc_auc=auc,
        f1=f1,
        accuracy=acc,
        brier_score=brier,
        positive_pred_rate=pos_rate,
        net_sharpe=net_sharpe,
        buy_and_hold_sharpe=bh_sharpe,
        num_trades=num_trades,
    )
