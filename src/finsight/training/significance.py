"""Paired statistical significance tests for autocorrelated financial ML predictions.

Implements:
1. Exact paired DeLong test (DeLong et al. 1988; Sun & Xu 2014 fast midrank algorithm)
   for comparing two ROC-AUCs on identical out-of-sample windows.
2. Paired contiguous block bootstrap for 95% confidence intervals and two-sided p-values
   of both ROC-AUC difference and Brier score difference under serial correlation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class DeLongResult:
    """Output of a paired two-sided DeLong test comparing Model A minus Model B."""

    n_samples: int
    n_pos: int
    n_neg: int
    auc_a: float
    auc_b: float
    auc_diff: float
    se_diff: float
    ci_low: float
    ci_high: float
    z_stat: float
    p_value: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass(frozen=True)
class BlockBootstrapResult:
    """Output of a paired contiguous block bootstrap (Model A minus Model B)."""

    n_samples: int
    block_size: int
    n_bootstrap: int
    auc_diff: float
    auc_ci_low: float
    auc_ci_high: float
    auc_p_value: float
    brier_diff: float  # negative means Model A has lower (better) Brier score
    brier_ci_low: float
    brier_ci_high: float
    brier_p_value: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute midranks (1-indexed) for a 1D array using O(N log N) sorting."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = sorted_x.shape[0]
    midranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        # Average 1-based rank over the tied span [i+1 .. j]
        avg_rank = 0.5 * ((i + 1) + j)
        midranks[i:j] = avg_rank
        i = j

    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out


def _fast_delong_auc_and_structural(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute ROC-AUC and DeLong structural components (V10, V01) via Sun & Xu (2014)."""
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    m = pos_scores.shape[0]
    n = neg_scores.shape[0]
    if m == 0 or n == 0:
        raise ValueError("DeLong test requires both positive and negative ground-truth samples")

    combined = np.concatenate([pos_scores, neg_scores])
    tx = _compute_midrank(pos_scores)
    ty = _compute_midrank(neg_scores)
    tz = _compute_midrank(combined)

    auc = float((np.sum(tz[:m]) - m * (m + 1) / 2.0) / (m * n))
    v10 = (tz[:m] - tx) / float(n)
    v01 = 1.0 - (tz[m:] - ty) / float(m)
    return auc, v10, v01


def paired_delong_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    alpha: float = 0.05,
) -> DeLongResult:
    """Run an exact paired two-sided DeLong test for AUC(A) - AUC(B)."""
    y = np.asarray(y_true, dtype=np.int64)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)

    if y.ndim != 1 or a.shape != y.shape or b.shape != y.shape:
        raise ValueError("y_true, scores_a, and scores_b must be 1D arrays of equal length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Prediction scores must be finite")

    auc_a, v10_a, v01_a = _fast_delong_auc_and_structural(y, a)
    auc_b, v10_b, v01_b = _fast_delong_auc_and_structural(y, b)

    m = int(v10_a.shape[0])
    n = int(v01_a.shape[0])

    # Covariance matrices of structural components for [A, B]
    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1) if m > 1 else np.zeros((2, 2))
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1) if n > 1 else np.zeros((2, 2))
    cov_auc = s10 / float(m) + s01 / float(n)

    diff = auc_a - auc_b
    var_diff = float(cov_auc[0, 0] + cov_auc[1, 1] - 2.0 * cov_auc[0, 1])
    var_diff = max(var_diff, 0.0)
    se_diff = float(np.sqrt(var_diff))

    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    if se_diff <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
        ci_low = diff
        ci_high = diff
    else:
        z_stat = diff / se_diff
        p_val = float(2.0 * norm.sf(abs(z_stat)))
        ci_low = diff - z_crit * se_diff
        ci_high = diff + z_crit * se_diff

    return DeLongResult(
        n_samples=int(y.shape[0]),
        n_pos=m,
        n_neg=n,
        auc_a=auc_a,
        auc_b=auc_b,
        auc_diff=diff,
        se_diff=se_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        z_stat=z_stat,
        p_value=p_val,
    )


def paired_block_bootstrap(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    *,
    block_size: int = 20,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BlockBootstrapResult:
    """Run paired contiguous block bootstrap for AUC and Brier differences (A minus B).

    Resamples contiguous blocks of length ``block_size`` with replacement to preserve
    local temporal autocorrelation of overlapping H-day rolling financial targets.
    """
    y = np.asarray(y_true, dtype=np.int64)
    a = np.clip(np.asarray(probs_a, dtype=np.float64), 0.0, 1.0)
    b = np.clip(np.asarray(probs_b, dtype=np.float64), 0.0, 1.0)

    if y.ndim != 1 or a.shape != y.shape or b.shape != y.shape:
        raise ValueError("y_true, probs_a, and probs_b must be 1D arrays of equal length")
    n_samples = int(y.shape[0])
    if n_samples < 4:
        raise ValueError(f"Need at least 4 samples for block bootstrap, got {n_samples}")
    if block_size < 1 or block_size > n_samples:
        raise ValueError(f"block_size must be in [1, {n_samples}], got {block_size}")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}")

    obs_auc_diff = float(roc_auc_score(y, a) - roc_auc_score(y, b))
    obs_brier_diff = float(brier_score_loss(y, a) - brier_score_loss(y, b))

    rng = np.random.default_rng(seed)
    max_start = n_samples - block_size
    n_blocks = int(np.ceil(n_samples / float(block_size)))
    offsets = np.arange(block_size, dtype=np.int64)

    auc_diffs: list[float] = []
    brier_diffs: list[float] = []
    brier_terms_diff = np.square(a - y) - np.square(b - y)

    for _ in range(n_bootstrap):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:n_samples]

        y_boot = y[idx]
        brier_diffs.append(float(np.mean(brier_terms_diff[idx])))

        # Only compute AUC if both classes appear in the bootstrap draw
        pos_count = int(np.sum(y_boot))
        if 0 < pos_count < n_samples:
            auc_boot = float(roc_auc_score(y_boot, a[idx]) - roc_auc_score(y_boot, b[idx]))
            auc_diffs.append(auc_boot)

    if len(auc_diffs) < 20:
        raise ValueError("Too few valid two-class bootstrap replicates to estimate AUC CI")

    auc_arr = np.asarray(auc_diffs, dtype=np.float64)
    brier_arr = np.asarray(brier_diffs, dtype=np.float64)

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)

    auc_ci_low, auc_ci_high = (
        float(np.percentile(auc_arr, low_q)),
        float(np.percentile(auc_arr, high_q)),
    )
    brier_ci_low, brier_ci_high = (
        float(np.percentile(brier_arr, low_q)),
        float(np.percentile(brier_arr, high_q)),
    )

    # Two-sided bootstrap p-value: 2 * min(P(diff <= 0), P(diff >= 0))
    auc_p = min(1.0, 2.0 * min(float(np.mean(auc_arr <= 0.0)), float(np.mean(auc_arr >= 0.0))))
    brier_p = min(
        1.0, 2.0 * min(float(np.mean(brier_arr <= 0.0)), float(np.mean(brier_arr >= 0.0)))
    )

    return BlockBootstrapResult(
        n_samples=n_samples,
        block_size=block_size,
        n_bootstrap=n_bootstrap,
        auc_diff=obs_auc_diff,
        auc_ci_low=auc_ci_low,
        auc_ci_high=auc_ci_high,
        auc_p_value=auc_p,
        brier_diff=obs_brier_diff,
        brier_ci_low=brier_ci_low,
        brier_ci_high=brier_ci_high,
        brier_p_value=brier_p,
    )
