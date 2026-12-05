"""Smoke, shape, Grad-CAM spatial resolution, and training tests for Phase 3 models."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from finsight.features.tabular import extract_tabular_features
from finsight.models import (
    CIFARResNet18,
    Conv1DBaseline,
    CustomGAFCNN,
    LightGBMBaseline,
    LogisticRegressionBaseline,
    MajorityBaseline,
    count_parameters,
)
from finsight.training import TrainConfig, predict_proba_pytorch, train_pytorch_classifier


def test_classical_baselines_fit_and_predict_valid_probabilities() -> None:
    rng = np.random.default_rng(7)
    train_win = rng.normal(0.0, 0.01, size=(120, 30))
    val_win = rng.normal(0.0, 0.01, size=(40, 30))
    # Separable volatility-like signal
    y_train = (np.std(train_win, axis=1) > np.median(np.std(train_win, axis=1))).astype(np.int64)
    y_val = (np.std(val_win, axis=1) > np.median(np.std(train_win, axis=1))).astype(np.int64)

    X_train = extract_tabular_features(train_win)
    X_val = extract_tabular_features(val_win)

    maj = MajorityBaseline().fit(X_train, y_train)
    logreg = LogisticRegressionBaseline(seed=42).fit(X_train, y_train)
    lgbm = LightGBMBaseline(seed=42, n_estimators=30, early_stopping_rounds=10).fit(
        X_train, y_train, X_val, y_val
    )

    for model in (maj, logreg, lgbm):
        probs = model.predict_proba(X_val)
        assert probs.shape == (40, 2)
        assert np.all(np.isfinite(probs))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
        assert model.num_parameters > 0


def test_cnn_forward_shapes_and_gradcam_spatial_resolution() -> None:
    cnn_1d = Conv1DBaseline(in_channels=1, num_classes=2)
    x_1d = torch.randn(4, 1, 30)
    out_1d = cnn_1d(x_1d)
    assert out_1d.shape == (4, 2)
    assert count_parameters(cnn_1d) > 0

    gaf_cnn = CustomGAFCNN(in_channels=2, num_classes=2)
    x_2d = torch.randn(4, 2, 30, 30)
    out_2d = gaf_cnn(x_2d)
    assert out_2d.shape == (4, 2)
    assert count_parameters(gaf_cnn) > 0

    # Verify Grad-CAM target layer retains >= 7x7 spatial map on 30x30 inputs
    captured: list[torch.Tensor] = []
    hook = gaf_cnn.get_gradcam_target_layer().register_forward_hook(
        lambda _m, _i, output: captured.append(output)
    )
    try:
        _ = gaf_cnn(x_2d)
    finally:
        hook.remove()

    assert len(captured) == 1
    assert captured[0].shape == (4, 128, 7, 7)


@pytest.mark.parametrize("in_channels", [2, 3])
def test_cifar_resnet18_forward_and_8x8_gradcam_resolution(in_channels: int) -> None:
    net = CIFARResNet18(in_channels=in_channels, num_classes=2, base_channels=32, dropout=0.3)
    x = torch.randn(4, in_channels, 30, 30)
    logits = net(x)
    assert logits.shape == (4, 2)
    assert 2_000_000 <= count_parameters(net) <= 3_500_000

    captured: list[torch.Tensor] = []
    hook = net.get_gradcam_target_layer().register_forward_hook(
        lambda _m, _i, output: captured.append(output)
    )
    try:
        _ = net(x)
    finally:
        hook.remove()

    assert len(captured) == 1
    assert captured[0].shape == (4, 256, 8, 8)


@pytest.mark.parametrize(
    ("input_mode", "gaf_mode"),
    [("1d_standardized", "both"), ("gaf_2d", "both"), ("gaf_2d", "both_mag")],
)
def test_pytorch_trainer_end_to_end_cpu_smoke(input_mode: str, gaf_mode: str) -> None:
    rng = np.random.default_rng(123)
    train_win = rng.normal(0.0, 0.01, size=(64, 30)).astype(np.float32)
    val_win = rng.normal(0.0, 0.01, size=(24, 30)).astype(np.float32)
    y_train = rng.integers(0, 2, size=64, dtype=np.int64)
    y_val = rng.integers(0, 2, size=24, dtype=np.int64)

    if input_mode == "1d_standardized":
        model: torch.nn.Module = Conv1DBaseline(in_channels=1, num_classes=2)
    elif gaf_mode == "both_mag":
        model = CIFARResNet18(in_channels=3, num_classes=2, base_channels=16)
    else:
        model = CustomGAFCNN(in_channels=2, num_classes=2)

    cfg = TrainConfig(epochs=2, batch_size=16, patience=2, seed=42, device="cpu")
    res = train_pytorch_classifier(
        model,
        train_win,
        y_train,
        val_win,
        y_val,
        input_mode=input_mode,  # type: ignore[arg-type]
        gaf_mode=gaf_mode,  # type: ignore[arg-type]
        config=cfg,
    )
    assert res.best_epoch >= 1
    assert np.isfinite(res.best_val_loss)

    probs = predict_proba_pytorch(
        model,
        val_win,
        input_mode=input_mode,  # type: ignore[arg-type]
        gaf_mode=gaf_mode,  # type: ignore[arg-type]
        train_mean=res.train_mean,
        train_std=res.train_std,
        device="cpu",
    )
    assert probs.shape == (24, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
