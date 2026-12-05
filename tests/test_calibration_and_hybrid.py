"""Tests for post-hoc temperature scaling, threshold calibration, and HybridCIFARResNet18."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score

from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models import HybridCIFARResNet18, count_parameters
from finsight.training import (
    TrainConfig,
    apply_temperature_scaling,
    fit_temperature_and_threshold,
    predict_logits_hybrid,
    train_hybrid_classifier,
)


def test_temperature_scaling_improves_overconfident_logits_preserving_auc() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=300, dtype=np.int64)
    # Create overconfident logits (multiplied by 6.0) with real signal + noise
    signal = np.where(y == 1, 1.0, -1.0) + rng.normal(0.0, 0.9, size=300)
    raw_logits = np.column_stack([-3.0 * signal, 3.0 * signal])

    cal = fit_temperature_and_threshold(raw_logits, y)
    assert cal.temperature > 1.2
    assert cal.val_nll_after < cal.val_nll_before
    assert 0.25 <= cal.threshold <= 0.75

    raw_probs = apply_temperature_scaling(raw_logits, 1.0)[:, 1]
    cal_probs = apply_temperature_scaling(raw_logits, cal.temperature)[:, 1]

    # Temperature scaling preserves ROC-AUC identically while lowering Brier score
    assert roc_auc_score(y, cal_probs) == pytest.approx(roc_auc_score(y, raw_probs), abs=1e-9)
    assert brier_score_loss(y, cal_probs) < brier_score_loss(y, raw_probs)


def test_hybrid_resnet18_forward_8x8_gradcam_and_cpu_smoke() -> None:
    net = HybridCIFARResNet18(
        in_channels=4,
        tabular_dim=len(TABULAR_FEATURE_NAMES),
        num_classes=2,
        base_channels=16,
        tabular_hidden=32,
        dropout=0.35,
    )
    assert 600_000 <= count_parameters(net) <= 900_000

    x_gaf = torch.randn(4, 4, 30, 30)
    x_tab = torch.randn(4, len(TABULAR_FEATURE_NAMES))
    logits = net(x_gaf, x_tab)
    assert logits.shape == (4, 2)

    captured: list[torch.Tensor] = []
    hook = net.get_gradcam_target_layer().register_forward_hook(
        lambda _m, _i, output: captured.append(output)
    )
    try:
        _ = net(x_gaf, x_tab)
    finally:
        hook.remove()
    assert len(captured) == 1
    assert captured[0].shape == (4, 128, 8, 8)

    # End-to-end CPU training + logit inference smoke test
    rng = np.random.default_rng(9)
    tr_win = rng.normal(0.0, 0.01, size=(48, 30)).astype(np.float32)
    va_win = rng.normal(0.0, 0.01, size=(16, 30)).astype(np.float32)
    tr_tab = extract_tabular_features(tr_win)
    va_tab = extract_tabular_features(va_win)
    tr_y = rng.integers(0, 2, size=48, dtype=np.int64)
    va_y = rng.integers(0, 2, size=16, dtype=np.int64)

    res = train_hybrid_classifier(
        net,
        tr_win,
        tr_tab,
        tr_y,
        va_win,
        va_tab,
        va_y,
        gaf_mode="both_shock",
        config=TrainConfig(epochs=2, batch_size=16, patience=2, seed=42, device="cpu"),
    )
    assert res.best_epoch >= 1
    out_logits = predict_logits_hybrid(
        net,
        va_win,
        va_tab,
        gaf_mode="both_shock",
        train_mean=res.train_mean,
        train_std=res.train_std,
        tabular_mean=res.tabular_mean,
        tabular_std=res.tabular_std,
        device="cpu",
    )
    assert out_logits.shape == (16, 2)
    assert np.all(np.isfinite(out_logits))
