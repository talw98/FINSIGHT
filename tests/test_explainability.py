"""Unit and concurrency tests for white-box LogReg attributions and thread-safe 8x8 Grad-CAM."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from finsight.explainability import (
    TEMPORAL_ORIENTATION_NOTE,
    ThreadSafeGradCAM,
    compute_logistic_attributions,
    render_gaf_channels_base64,
    render_gradcam_overlay_base64,
)
from finsight.features.gaf import GAFEncoder
from finsight.features.tabular import TABULAR_FEATURE_NAMES, extract_tabular_features
from finsight.models import CIFARResNet18, LogisticRegressionBaseline


def test_whitebox_logistic_attribution_exact_identity() -> None:
    """Verify intercept + sum(coef_i * x_scaled_i) == raw_logit and matches predict_proba."""
    rng = np.random.default_rng(42)
    windows = rng.normal(0.0, 0.012, size=(120, 30))
    x_tab = extract_tabular_features(windows)
    # Create a non-trivial target driven by volatility
    y = (x_tab[:, 5] > np.median(x_tab[:, 5])).astype(np.int64)

    model = LogisticRegressionBaseline(c_reg=0.5, seed=42).fit(x_tab, y)

    for idx in (0, 15, 73):
        res = compute_logistic_attributions(
            model.pipeline,
            x_tab[idx],
            feature_names=TABULAR_FEATURE_NAMES,
            decision_threshold=0.5,
            top_k=5,
        )
        assert len(res.contributions) == len(TABULAR_FEATURE_NAMES) == 22

        reconstructed_logit = res.intercept + sum(c.contribution for c in res.contributions)
        assert reconstructed_logit == pytest.approx(res.raw_logit, abs=1e-10)

        expected_prob = float(1.0 / (1.0 + np.exp(-res.raw_logit)))
        assert res.probability_positive == pytest.approx(expected_prob, abs=1e-10)

        sklearn_prob = float(model.predict_proba(x_tab[idx : idx + 1])[0, 1])
        assert res.probability_positive == pytest.approx(sklearn_prob, abs=1e-10)

        # Contributions sorted descending by absolute magnitude
        abs_vals = [abs(c.contribution) for c in res.contributions]
        assert abs_vals == sorted(abs_vals, reverse=True)
        assert all(c.contribution > 0.0 for c in res.top_positive)
        assert all(c.contribution < 0.0 for c in res.top_negative)
        assert len(res.top_positive) <= 5
        assert len(res.top_negative) <= 5

        as_dict = res.to_dict()
        assert as_dict["raw_logit"] == pytest.approx(res.raw_logit)


def test_gradcam_shape_bounds_faithfulness_and_hook_cleanup() -> None:
    """Verify 8x8 -> 30x30 shapes, [0, 1] bounds, PNG rendering, and zero leaked hooks."""
    torch.manual_seed(7)
    model = CIFARResNet18(in_channels=4, num_classes=2, base_channels=16, dropout=0.2).eval()
    gradcam = ThreadSafeGradCAM(model, temperature=2.5, decision_threshold=0.49)

    rng = np.random.default_rng(7)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=31)))
    encoder = GAFEncoder(mode="both_shock", input_representation="log_returns", scale_std=0.01)
    gaf_img = encoder.transform_prices(prices)  # (4, 30, 30)
    x_tensor = torch.from_numpy(gaf_img).unsqueeze(0)

    target_layer = model.get_gradcam_target_layer()
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0

    pred_only = gradcam.predict_only(x_tensor)
    cam_res = gradcam.compute(x_tensor)

    # Zero hooks left registered after compute()
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0

    assert cam_res.raw_cam_8x8.shape == (8, 8)
    assert cam_res.heatmap.shape == (30, 30)
    assert np.all(np.isfinite(cam_res.raw_cam_8x8))
    assert np.all(np.isfinite(cam_res.heatmap))
    assert float(cam_res.raw_cam_8x8.min()) >= 0.0
    assert float(cam_res.raw_cam_8x8.max()) <= 1.0
    assert float(cam_res.heatmap.min()) >= 0.0
    assert float(cam_res.heatmap.max()) <= 1.0
    assert cam_res.temporal_orientation == TEMPORAL_ORIENTATION_NOTE

    # Faithfulness: Grad-CAM prediction strictly matches model's own predict_only()
    assert cam_res.predicted_class == pred_only["predicted_class"]
    assert cam_res.probability_positive == pytest.approx(
        pred_only["probability_positive"], abs=1e-6
    )

    # PNG rendering checks (valid PNG magic header)
    overlay_b64 = render_gradcam_overlay_base64(gaf_img, cam_res.heatmap, base_channel=0)
    raw_png = base64.b64decode(overlay_b64)
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    channels_b64 = render_gaf_channels_base64(gaf_img)
    assert base64.b64decode(channels_b64).startswith(b"\x89PNG\r\n\x1a\n")


def test_gradcam_cleans_up_hooks_even_on_error() -> None:
    model = CIFARResNet18(in_channels=4, num_classes=2, base_channels=16).eval()
    gradcam = ThreadSafeGradCAM(model)
    target_layer = model.get_gradcam_target_layer()

    # Wrong channel count triggers RuntimeError inside forward pass
    bad_input = torch.randn(1, 2, 30, 30)
    with pytest.raises(RuntimeError):
        gradcam.compute(bad_input)

    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0


def test_gradcam_thread_safety_under_concurrent_requests() -> None:
    """Prove zero race conditions or cross-thread contamination across 8 worker threads."""
    torch.manual_seed(123)
    model = CIFARResNet18(in_channels=4, num_classes=2, base_channels=16, dropout=0.3).eval()
    gradcam = ThreadSafeGradCAM(model, temperature=2.0, decision_threshold=0.5)

    rng = np.random.default_rng(123)
    inputs = [
        torch.from_numpy(rng.normal(0.0, 1.0, size=(1, 4, 30, 30)).astype(np.float32))
        for _ in range(6)
    ]

    # Compute sequential golden references
    expected = [gradcam.compute(x) for x in inputs]

    # Run 24 concurrent calls across 8 threads sharing the exact same model & GradCAM instance
    def _worker(job_idx: int) -> tuple[int, np.ndarray, float, str]:
        inp_idx = job_idx % len(inputs)
        res = gradcam.compute(inputs[inp_idx])
        png_b64 = render_gradcam_overlay_base64(inputs[inp_idx][0].numpy(), res.heatmap)
        return inp_idx, res.heatmap, res.probability_positive, png_b64

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(24)))

    for inp_idx, heatmap, prob_pos, png_b64 in results:
        np.testing.assert_allclose(heatmap, expected[inp_idx].heatmap, rtol=1e-5, atol=1e-5)
        assert prob_pos == pytest.approx(expected[inp_idx].probability_positive, abs=1e-6)
        assert base64.b64decode(png_b64).startswith(b"\x89PNG\r\n\x1a\n")

    target_layer = model.get_gradcam_target_layer()
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0
