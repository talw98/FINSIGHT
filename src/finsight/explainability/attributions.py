"""Exact white-box feature attributions for the @production Logistic Regression model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from finsight.features.tabular import TABULAR_FEATURE_NAMES


@dataclass(frozen=True)
class FeatureContribution:
    """Single feature's exact linear contribution in log-odds space."""

    name: str
    raw_value: float
    scaled_value: float
    coefficient: float
    contribution: float  # exact: coefficient * scaled_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "raw_value": self.raw_value,
            "scaled_value": self.scaled_value,
            "coefficient": self.coefficient,
            "contribution": self.contribution,
        }


@dataclass(frozen=True)
class LinearAttributionResult:
    """Exact additive log-odds decomposition for a single Logistic Regression prediction.

    Satisfies the mathematical identity:
        intercept + sum(c.contribution for c in contributions) == raw_logit
        sigmoid(raw_logit) == probability_positive
    """

    intercept: float
    raw_logit: float
    probability_positive: float
    predicted_label: int
    decision_threshold: float
    contributions: tuple[FeatureContribution, ...]
    top_positive: tuple[FeatureContribution, ...]
    top_negative: tuple[FeatureContribution, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "intercept": self.intercept,
            "raw_logit": self.raw_logit,
            "probability_positive": self.probability_positive,
            "predicted_label": self.predicted_label,
            "decision_threshold": self.decision_threshold,
            "top_positive": [c.to_dict() for c in self.top_positive],
            "top_negative": [c.to_dict() for c in self.top_negative],
            "contributions": [c.to_dict() for c in self.contributions],
        }


def compute_logistic_attributions(
    pipeline: Pipeline,
    x_raw: np.ndarray,
    *,
    feature_names: Sequence[str] = TABULAR_FEATURE_NAMES,
    decision_threshold: float = 0.5,
    top_k: int = 5,
) -> LinearAttributionResult:
    """Compute exact per-feature log-odds attributions for a standardized Logistic Regression.

    Args:
        pipeline: Fitted sklearn ``Pipeline`` containing ``"scaler"`` and ``"clf"`` steps.
        x_raw: Raw 1D feature vector of shape ``(F,)`` or 2D ``(1, F)``.
        feature_names: Ordered feature names matching ``x_raw``.
        decision_threshold: Probability cutoff for class 1 (High Vol / UP).
        top_k: Number of top positive and top negative drivers to return.

    Returns:
        ``LinearAttributionResult`` with verified exact additive decomposition.
    """
    if "scaler" not in pipeline.named_steps or "clf" not in pipeline.named_steps:
        raise ValueError("pipeline must contain 'scaler' and 'clf' named steps")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    arr = np.asarray(x_raw, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected single sample (1, F), got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 1:
        raise ValueError(f"x_raw must be 1D (F,) or 2D (1, F), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x_raw contains NaN or Inf values")

    n_features = arr.shape[0]
    if len(feature_names) != n_features:
        raise ValueError(
            f"feature_names length ({len(feature_names)}) != x_raw length ({n_features})"
        )

    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    x_2d = arr[None, :]
    x_scaled_2d = np.asarray(scaler.transform(x_2d), dtype=np.float64)
    x_scaled = x_scaled_2d[0]

    coefs = np.asarray(clf.coef_, dtype=np.float64).reshape(-1)
    if coefs.shape[0] != n_features:
        raise ValueError(f"Model expects {coefs.shape[0]} features, got {n_features}")
    intercept = float(np.asarray(clf.intercept_, dtype=np.float64).reshape(-1)[0])

    contribs_vec = coefs * x_scaled
    raw_logit = float(intercept + np.sum(contribs_vec))

    # Cross-check exact equivalence against sklearn's own decision_function
    sklearn_logit = float(np.asarray(clf.decision_function(x_scaled_2d), dtype=np.float64)[0])
    if abs(raw_logit - sklearn_logit) > 1e-8:
        raise RuntimeError(
            f"Attribution identity mismatch: intercept + sum(contribs)={raw_logit:.12f} "
            f"!= sklearn decision_function={sklearn_logit:.12f}"
        )

    prob_pos = float(np.asarray(clf.predict_proba(x_scaled_2d), dtype=np.float64)[0, 1])
    pred_label = 1 if prob_pos >= decision_threshold else 0

    all_contribs = [
        FeatureContribution(
            name=str(name),
            raw_value=float(raw_v),
            scaled_value=float(scaled_v),
            coefficient=float(coef_v),
            contribution=float(contrib_v),
        )
        for name, raw_v, scaled_v, coef_v, contrib_v in zip(
            feature_names, arr, x_scaled, coefs, contribs_vec, strict=True
        )
    ]

    # Sort all contributions by absolute magnitude descending
    sorted_abs = tuple(sorted(all_contribs, key=lambda c: abs(c.contribution), reverse=True))
    top_pos = tuple(
        sorted(
            (c for c in all_contribs if c.contribution > 0.0),
            key=lambda c: c.contribution,
            reverse=True,
        )[:top_k]
    )
    top_neg = tuple(
        sorted(
            (c for c in all_contribs if c.contribution < 0.0),
            key=lambda c: c.contribution,
        )[:top_k]
    )

    return LinearAttributionResult(
        intercept=intercept,
        raw_logit=raw_logit,
        probability_positive=prob_pos,
        predicted_label=pred_label,
        decision_threshold=float(decision_threshold),
        contributions=sorted_abs,
        top_positive=top_pos,
        top_negative=top_neg,
    )
