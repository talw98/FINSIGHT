"""Post-hoc temperature scaling and decision-threshold calibration fit strictly on inner val."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class CalibrationParams:
    """Frozen post-hoc calibration parameters fit on an inner validation split."""

    temperature: float
    threshold: float
    val_nll_before: float
    val_nll_after: float
    val_f1_at_threshold: float


def _softmax_2class(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs: np.ndarray = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    return probs


def _nll_loss(logits: np.ndarray, y_true: np.ndarray, temperature: float) -> float:
    probs = _softmax_2class(logits / temperature)
    p_true = np.clip(probs[np.arange(y_true.shape[0]), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply a scalar temperature T > 0 to 2-class logits and return calibrated probabilities."""
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError(f"temperature must be finite positive, got {temperature}")
    logits_arr = np.asarray(logits, dtype=np.float64)
    if logits_arr.ndim != 2 or logits_arr.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) logits, got shape {logits_arr.shape}")
    return _softmax_2class(logits_arr / temperature)


def fit_temperature_and_threshold(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    *,
    temp_bounds: tuple[float, float] = (0.1, 10.0),
    threshold_grid: tuple[float, float, int] = (0.25, 0.75, 51),
) -> CalibrationParams:
    """Fit scalar temperature (minimizing NLL) and F1-optimal threshold strictly on inner val.

    Temperature scaling is strictly order-preserving (ROC-AUC unchanged) while fixing
    overconfident neural network probabilities (lowering Brier score / NLL).
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f"Expected (N, 2) val_logits, got shape {logits.shape}")
    if y.shape[0] != logits.shape[0] or y.size == 0:
        raise ValueError("val_labels must be non-empty and match val_logits rows")

    nll_before = _nll_loss(logits, y, temperature=1.0)
    opt = minimize_scalar(
        lambda t: _nll_loss(logits, y, float(t)),
        bounds=temp_bounds,
        method="bounded",
    )
    best_temp = float(opt.x)
    nll_after = _nll_loss(logits, y, temperature=best_temp)

    cal_probs = apply_temperature_scaling(logits, best_temp)[:, 1]
    t_min, t_max, t_count = threshold_grid
    candidates = np.linspace(t_min, t_max, t_count)

    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in candidates:
        preds = (cal_probs >= thresh).astype(np.int64)
        score = float(f1_score(y, preds, zero_division=0))
        # On exact F1 ties, prefer the threshold closer to 0.50 for stability
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and abs(thresh - 0.5) < abs(best_thresh - 0.5)
        ):
            best_f1 = score
            best_thresh = float(thresh)

    return CalibrationParams(
        temperature=best_temp,
        threshold=best_thresh,
        val_nll_before=nll_before,
        val_nll_after=nll_after,
        val_f1_at_threshold=best_f1,
    )
