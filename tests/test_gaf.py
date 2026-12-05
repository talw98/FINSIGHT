"""Mathematical invariant, parity, stability, and training-serving skew tests for GAF."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from finsight.data.windowing import chronological_split
from finsight.features.gaf import (
    GAFEncoder,
    encode_gaf_numpy,
    encode_gaf_torch,
    normalize_windows_numpy,
    prices_to_log_returns,
)


def _reference_gaf_explicit_trig(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Direct textbook arccos / cos(phi_i + phi_j) / sin(phi_i - phi_j) reference."""
    x_norm = normalize_windows_numpy(window)
    phi = np.arccos(x_norm)
    gasf = np.cos(phi[:, None] + phi[None, :])
    gadf = np.sin(phi[:, None] - phi[None, :])
    return gasf, gadf


def test_gaf_matches_explicit_trigonometric_definition() -> None:
    rng = np.random.default_rng(7)
    windows = rng.normal(0.0, 0.02, size=(10, 30))

    encoded = encode_gaf_numpy(windows, mode="both", dtype=np.float64)
    assert encoded.shape == (10, 2, 30, 30)

    for idx in range(windows.shape[0]):
        ref_gasf, ref_gadf = _reference_gaf_explicit_trig(windows[idx])
        np.testing.assert_allclose(encoded[idx, 0], ref_gasf, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(encoded[idx, 1], ref_gadf, rtol=1e-12, atol=1e-12)


def test_gaf_mathematical_invariants() -> None:
    rng = np.random.default_rng(99)
    windows = rng.normal(0.0, 0.015, size=(16, 25))
    encoded = encode_gaf_numpy(windows, mode="both", dtype=np.float64)

    gasf = encoded[:, 0]
    gadf = encoded[:, 1]

    # Bounds strictly in [-1, 1]
    assert np.all(np.isfinite(encoded))
    assert float(encoded.min()) >= -1.0
    assert float(encoded.max()) <= 1.0

    # GASF is symmetric: G[i, j] == G[j, i]
    np.testing.assert_allclose(gasf, np.swapaxes(gasf, -1, -2), rtol=0.0, atol=1e-12)

    # GADF is skew-symmetric: G[i, j] == -G[j, i] and diagonal is identically 0
    np.testing.assert_allclose(gadf, -np.swapaxes(gadf, -1, -2), rtol=0.0, atol=1e-12)
    diagonals = np.diagonal(gadf, axis1=-2, axis2=-1)
    np.testing.assert_array_equal(diagonals, np.zeros_like(diagonals))

    # Positive affine (scale + shift) invariance: GAF(a * x + b) == GAF(x) for a > 0
    transformed = 7.5 * windows - 123.45
    encoded_transformed = encode_gaf_numpy(transformed, mode="both", dtype=np.float64)
    np.testing.assert_allclose(encoded, encoded_transformed, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    ("mode", "expected_channels"),
    [("gasf", 1), ("gadf", 1), ("both", 2), ("both_mag", 3), ("both_shock", 4)],
)
def test_gaf_output_shapes_for_1d_and_2d(mode: str, expected_channels: int) -> None:
    rng = np.random.default_rng(11)
    w_1d = rng.normal(size=20)
    w_2d = rng.normal(size=(8, 20))

    out_1d = encode_gaf_numpy(w_1d, mode=mode)  # type: ignore[arg-type]
    out_2d = encode_gaf_numpy(w_2d, mode=mode)  # type: ignore[arg-type]

    assert out_1d.shape == (expected_channels, 20, 20)
    assert out_2d.shape == (8, expected_channels, 20, 20)
    assert out_1d.dtype == np.float32
    assert out_2d.dtype == np.float32


def test_gaf_3ch_magnitude_invariants_scale_sensitivity_and_parity() -> None:
    rng = np.random.default_rng(314)
    windows = rng.normal(0.0, 0.01, size=(10, 30)).astype(np.float64)
    windows[2, :] = 0.0  # Flat window inside batch
    scale_mean = 0.0005
    scale_std = 0.012

    out_2ch = encode_gaf_numpy(windows, mode="both", dtype=np.float64)
    out_3ch = encode_gaf_numpy(
        windows,
        mode="both_mag",
        dtype=np.float64,
        scale_mean=scale_mean,
        scale_std=scale_std,
    )
    assert out_3ch.shape == (10, 3, 30, 30)
    assert np.all(np.isfinite(out_3ch))

    # Channels 0 & 1 match standard 2-ch GASF+GADF identically
    np.testing.assert_array_equal(out_3ch[:, :2], out_2ch)

    # Channel 2 (magnitude) is symmetric and strictly in [0, 1]
    mag = out_3ch[:, 2]
    assert float(mag.min()) >= 0.0
    assert float(mag.max()) <= 1.0
    np.testing.assert_allclose(mag, np.swapaxes(mag, -1, -2), rtol=0.0, atol=1e-12)

    # Scale sensitivity: 10x larger volatility leaves GASF/GADF unchanged but increases magnitude ch
    high_vol = 10.0 * windows
    out_high = encode_gaf_numpy(
        high_vol,
        mode="both_mag",
        dtype=np.float64,
        scale_mean=0.0,
        scale_std=scale_std,
    )
    out_low = encode_gaf_numpy(
        windows,
        mode="both_mag",
        dtype=np.float64,
        scale_mean=0.0,
        scale_std=scale_std,
    )
    np.testing.assert_allclose(out_high[:, :2], out_low[:, :2], rtol=1e-10, atol=1e-10)
    assert float(out_high[0, 2].mean()) > float(out_low[0, 2].mean())

    # NumPy vs PyTorch parity & autograd finiteness for 3-ch both_mag
    th_out = encode_gaf_torch(
        torch.from_numpy(windows.astype(np.float32)),
        mode="both_mag",
        scale_mean=scale_mean,
        scale_std=scale_std,
    )
    np.testing.assert_allclose(
        th_out.numpy(),
        out_3ch.astype(np.float32),
        rtol=1e-6,
        atol=1e-6,
    )

    x_grad = torch.tensor(windows[0], dtype=torch.float32, requires_grad=True)
    y = encode_gaf_torch(x_grad, mode="both_mag", scale_mean=scale_mean, scale_std=scale_std)
    y.pow(2).mean().backward()
    assert x_grad.grad is not None
    assert torch.isfinite(x_grad.grad).all()

    # Invalid scale_std must raise
    with pytest.raises(ValueError, match="scale_std"):
        encode_gaf_numpy(windows, mode="both_mag", scale_std=0.0)


def test_gaf_4ch_shock_non_saturation_asymmetry_and_parity() -> None:
    """Verify log1p magnitude non-saturation, downside-shock asymmetry, and PyTorch parity."""
    scale_mean = 0.0
    scale_std = 0.01
    # Purely positive vs purely negative shocks of identical magnitude
    pos_window = np.full(20, 0.03, dtype=np.float64)
    pos_window[0] = 0.06  # 6-sigma positive shock
    neg_window = -pos_window  # 6-sigma negative shock
    mild_window = np.full(20, 0.01, dtype=np.float64)
    mild_window[0] = 0.02

    batch = np.stack([pos_window, neg_window, mild_window], axis=0)
    out = encode_gaf_numpy(
        batch,
        mode="both_shock",
        dtype=np.float64,
        scale_mean=scale_mean,
        scale_std=scale_std,
    )
    assert out.shape == (3, 4, 20, 20)
    assert np.all(np.isfinite(out))

    # Channel 2 (log1p magnitude) is symmetric, >= 0, and strictly distinguishes 6-sigma vs 2-sigma
    log_mag = out[:, 2]
    assert float(log_mag.min()) >= 0.0
    np.testing.assert_allclose(log_mag, np.swapaxes(log_mag, -1, -2), atol=1e-12)
    assert float(log_mag[0, 0, 0]) > float(log_mag[2, 0, 0]) + 0.5

    # Channel 3 (downside shock) is symmetric, 0 on purely positive shocks, positive on selloffs
    down_shock = out[:, 3]
    np.testing.assert_allclose(down_shock, np.swapaxes(down_shock, -1, -2), atol=1e-12)
    np.testing.assert_allclose(down_shock[0], 0.0, atol=1e-12)
    assert float(down_shock[1].mean()) > 1.0

    # NumPy vs PyTorch parity + finite autograd
    th_out = encode_gaf_torch(
        torch.from_numpy(batch.astype(np.float32)),
        mode="both_shock",
        scale_mean=scale_mean,
        scale_std=scale_std,
    )
    np.testing.assert_allclose(th_out.numpy(), out.astype(np.float32), rtol=1e-6, atol=1e-6)

    x_grad = torch.tensor(neg_window, dtype=torch.float32, requires_grad=True)
    y = encode_gaf_torch(x_grad, mode="both_shock", scale_mean=scale_mean, scale_std=scale_std)
    y.pow(2).mean().backward()
    assert x_grad.grad is not None
    assert torch.isfinite(x_grad.grad).all()


def test_flat_window_division_by_zero_guard_numpy_and_torch() -> None:
    flat_windows = np.array(
        [
            np.full(15, 0.0),
            np.full(15, 42.5),
            np.full(15, 100.0) + np.linspace(0.0, 1e-15, 15),  # span < eps
        ],
        dtype=np.float64,
    )

    np_out = encode_gaf_numpy(flat_windows, mode="both", eps=1e-12, dtype=np.float64)
    assert np.all(np.isfinite(np_out))
    # phi = pi/2 everywhere => GASF = cos(pi) = -1, GADF = sin(0) = 0
    np.testing.assert_allclose(np_out[:, 0], -1.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(np_out[:, 1], 0.0, rtol=0.0, atol=1e-12)

    torch_out = encode_gaf_torch(torch.from_numpy(flat_windows), mode="both", eps=1e-12)
    assert torch.isfinite(torch_out).all()
    np.testing.assert_allclose(torch_out.numpy(), np_out, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["gasf", "gadf", "both"])
def test_numpy_and_torch_parity_and_autograd(mode: str) -> None:
    rng = np.random.default_rng(2026)
    batch = rng.normal(0.0, 0.01, size=(12, 30)).astype(np.float32)
    # Inject a flat row inside a mixed batch
    batch[4, :] = 0.0

    np_2d = encode_gaf_numpy(batch, mode=mode, dtype=np.float32)  # type: ignore[arg-type]
    th_2d = encode_gaf_torch(torch.from_numpy(batch), mode=mode)  # type: ignore[arg-type]
    assert th_2d.shape == np_2d.shape
    assert th_2d.dtype == torch.float32
    np.testing.assert_allclose(th_2d.numpy(), np_2d, rtol=1e-6, atol=1e-6)

    # 1D parity
    np_1d = encode_gaf_numpy(batch[0], mode=mode, dtype=np.float32)  # type: ignore[arg-type]
    th_1d = encode_gaf_torch(torch.from_numpy(batch[0]), mode=mode)  # type: ignore[arg-type]
    np.testing.assert_allclose(th_1d.numpy(), np_1d, rtol=1e-6, atol=1e-6)

    # Differentiability check on non-flat interior points
    x_grad = torch.tensor(batch[0], dtype=torch.float32, requires_grad=True)
    y = encode_gaf_torch(x_grad, mode=mode)  # type: ignore[arg-type]
    loss = y.pow(2).mean()
    loss.backward()
    assert x_grad.grad is not None
    assert torch.isfinite(x_grad.grad).all()


def test_training_serving_skew_zero(synthetic_ohlcv_df: pd.DataFrame) -> None:
    """Offline training pipeline and online raw-price serving path must be bitwise identical."""
    dataset = chronological_split(
        synthetic_ohlcv_df,
        window_length=30,
        horizon=5,
        purge_gap=35,
        input_representation="log_returns",
        task="direction",
    )
    encoder = GAFEncoder(mode="both", input_representation="log_returns", dtype="float32")

    # Offline training path: encode pre-windowed log-returns
    offline_batch = encoder.transform_windows(dataset.test.windows[:10])

    # Online serving path: encode raw closing price windows directly
    online_batch = encoder.transform_prices(dataset.test.raw_price_windows[:10])
    np.testing.assert_array_equal(offline_batch, online_batch)

    # Single-sample serving path
    online_single = encoder.transform_prices(dataset.test.raw_price_windows[0])
    np.testing.assert_array_equal(offline_batch[0], online_single)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="NaN or Inf"):
        encode_gaf_numpy(np.array([1.0, np.nan, 2.0]))

    with pytest.raises(ValueError, match="strictly positive"):
        prices_to_log_returns(np.array([100.0, 0.0, 102.0]))

    with pytest.raises(ValueError, match="Unsupported GAF mode"):
        encode_gaf_numpy(np.array([1.0, 2.0, 3.0]), mode="invalid")  # type: ignore[arg-type]
