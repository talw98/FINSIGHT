"""Vectorized NumPy and PyTorch Gramian Angular Field (GAF) encoders.

Computes exact Gramian Angular Summation Fields (GASF) and Gramian Angular Difference
Fields (GADF) directly via trigonometric identities on per-window min-max normalized
sequences in [-1, 1], with explicit division-by-zero guards for flat windows:

    phi_i = arccos(x_tilde_i) in [0, pi]
    cos(phi_i) = x_tilde_i,   sin(phi_i) = sqrt(1 - x_tilde_i^2) >= 0

    GASF[i, j] = cos(phi_i + phi_j) = x_tilde_i * x_tilde_j - sin(phi_i) * sin(phi_j)
    GADF[i, j] = sin(phi_i - phi_j) = sin(phi_i) * x_tilde_j - x_tilde_i * sin(phi_j)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    import torch

GAFMode = Literal["gasf", "gadf", "both"]
InputRepresentation = Literal["log_returns", "prices"]


def prices_to_log_returns(prices: np.ndarray) -> np.ndarray:
    """Convert 1D (L,) or 2D (N, L) strictly positive price windows to daily log-returns.

    Args:
        prices: Strictly positive finite price array of shape ``(L,)`` or ``(N, L)`` with ``L >= 2``.

    Returns:
        Log-returns array of shape ``(L - 1,)`` or ``(N, L - 1)``.
    """
    arr = np.asarray(prices, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"prices must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[-1] < 2:
        raise ValueError(f"At least 2 prices are required to compute log-returns, got {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("All prices must be strictly positive finite numbers")

    return np.asarray(np.diff(np.log(arr), axis=-1), dtype=np.float64)


def normalize_windows_numpy(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Per-window min-max normalize 1D (W,) or 2D (N, W) windows to [-1, 1].

    Flat windows (where ``max - min <= eps``) are mapped safely to all zeros
    (corresponding to ``phi = pi / 2``) rather than dividing by zero.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")

    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Input must be 1D or 2D, got shape {arr.shape}")
    if arr.shape[-1] < 2:
        raise ValueError(f"Window length must be >= 2, got {arr.shape[-1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or Inf values")

    is_1d = arr.ndim == 1
    x_2d = arr[None, :] if is_1d else arr

    x_min = np.min(x_2d, axis=1, keepdims=True)
    x_max = np.max(x_2d, axis=1, keepdims=True)
    span = x_max - x_min

    # Avoid division by zero on flat windows; overwrite those rows with 0.0
    safe_span = np.where(span > eps, span, 1.0)
    scaled = 2.0 * (x_2d - x_min) / safe_span - 1.0
    scaled = np.where(span > eps, scaled, 0.0)
    scaled = np.clip(scaled, -1.0, 1.0)

    return scaled[0] if is_1d else scaled


def encode_gaf_numpy(
    x: np.ndarray,
    mode: GAFMode = "both",
    eps: float = 1e-12,
    dtype: np.dtype[np.floating] | type[np.floating] | str = np.float32,
) -> np.ndarray:
    """Encode 1D (W,) or 2D (N, W) time-series windows into GAF images using NumPy.

    Args:
        x: Input windows of shape ``(W,)`` or ``(N, W)``.
        mode: ``"gasf"`` (1 channel), ``"gadf"`` (1 channel), or ``"both"`` (2 channels: [GASF, GADF]).
        eps: Flat-window span threshold for division-by-zero guard.
        dtype: Output floating-point dtype (default ``np.float32``).

    Returns:
        Array of shape ``(C, W, W)`` for 1D input or ``(N, C, W, W)`` for 2D input.
    """
    if mode not in ("gasf", "gadf", "both"):
        raise ValueError(f"Unsupported GAF mode: {mode!r}. Expected 'gasf', 'gadf', or 'both'.")

    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x_norm = normalize_windows_numpy(arr, eps=eps)
    if is_1d:
        x_norm = x_norm[None, :]

    sin_phi = np.sqrt(np.clip(1.0 - np.square(x_norm), 0.0, 1.0))

    channels: list[np.ndarray] = []
    if mode in ("gasf", "both"):
        gasf = x_norm[:, :, None] * x_norm[:, None, :] - sin_phi[:, :, None] * sin_phi[:, None, :]
        channels.append(np.clip(gasf, -1.0, 1.0))

    if mode in ("gadf", "both"):
        gadf = sin_phi[:, :, None] * x_norm[:, None, :] - x_norm[:, :, None] * sin_phi[:, None, :]
        channels.append(np.clip(gadf, -1.0, 1.0))

    out: np.ndarray = np.stack(channels, axis=1).astype(dtype, copy=False)
    return np.asarray(out[0]) if is_1d else out


def encode_gaf_torch(
    x: torch.Tensor,
    mode: GAFMode = "both",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Encode 1D (W,) or 2D (N, W) PyTorch tensors into GAF tensors.

    Preserves device and dtype, avoids division-by-zero on flat windows, and matches
    ``encode_gaf_numpy`` to floating-point precision.
    """
    import torch

    if mode not in ("gasf", "gadf", "both"):
        raise ValueError(f"Unsupported GAF mode: {mode!r}. Expected 'gasf', 'gadf', or 'both'.")
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")
    if x.ndim not in (1, 2):
        raise ValueError(f"Input tensor must be 1D or 2D, got shape {tuple(x.shape)}")
    if x.shape[-1] < 2:
        raise ValueError(f"Window length must be >= 2, got {x.shape[-1]}")
    if not torch.isfinite(x).all():
        raise ValueError("Input tensor contains NaN or Inf values")

    out_dtype = x.dtype if x.is_floating_point() else torch.float32
    is_1d = x.ndim == 1
    x_2d = x.unsqueeze(0) if is_1d else x

    # Perform normalization and trig algebra in float64 for numerical stability
    x_f64 = x_2d.to(dtype=torch.float64)
    x_min = x_f64.amin(dim=1, keepdim=True)
    x_max = x_f64.amax(dim=1, keepdim=True)
    span = x_max - x_min

    non_flat = span > eps
    safe_span = torch.where(non_flat, span, torch.ones_like(span))
    x_norm = 2.0 * (x_f64 - x_min) / safe_span - 1.0
    x_norm = torch.where(non_flat, x_norm, torch.zeros_like(x_norm))
    x_norm = x_norm.clamp(-1.0, 1.0)

    # Guard sqrt'(0) = inf when autograd is active on endpoints where x_norm == +/-1
    sqrt_min = 1e-15 if (torch.is_grad_enabled() and x.requires_grad) else 0.0
    sin_phi = torch.sqrt((1.0 - x_norm.square()).clamp(min=sqrt_min, max=1.0))

    channels: list[torch.Tensor] = []
    if mode in ("gasf", "both"):
        gasf = x_norm.unsqueeze(2) * x_norm.unsqueeze(1) - sin_phi.unsqueeze(2) * sin_phi.unsqueeze(
            1
        )
        channels.append(gasf.clamp(-1.0, 1.0))

    if mode in ("gadf", "both"):
        gadf = sin_phi.unsqueeze(2) * x_norm.unsqueeze(1) - x_norm.unsqueeze(2) * sin_phi.unsqueeze(
            1
        )
        channels.append(gadf.clamp(-1.0, 1.0))

    out = torch.stack(channels, dim=1).to(dtype=out_dtype)
    return out.squeeze(0) if is_1d else out


@dataclass(frozen=True)
class GAFEncoder:
    """Unified GAF preprocessing transformer shared between offline training and online serving."""

    mode: GAFMode = "both"
    input_representation: InputRepresentation = "log_returns"
    eps: float = 1e-12
    dtype: str = "float32"

    @property
    def num_channels(self) -> int:
        return 2 if self.mode == "both" else 1

    def transform_windows(self, windows: np.ndarray) -> np.ndarray:
        """Encode already-prepared windows (log-returns or prices) into GAF images."""
        return encode_gaf_numpy(windows, mode=self.mode, eps=self.eps, dtype=self.dtype)

    def transform_prices(self, prices: np.ndarray) -> np.ndarray:
        """Encode raw chronological price windows directly using the configured representation.

        This is the canonical serving entrypoint: when ``input_representation == "log_returns"``,
        a raw price vector of length ``W + 1`` is converted to ``W`` log-returns before GAF
        encoding, guaranteeing zero training-serving skew.
        """
        if self.input_representation == "log_returns":
            features = prices_to_log_returns(prices)
        else:
            features = np.asarray(prices, dtype=np.float64)
        return self.transform_windows(features)

    def transform_torch(self, windows: torch.Tensor) -> torch.Tensor:
        """Encode prepared PyTorch window tensors into GAF tensors."""
        return encode_gaf_torch(windows, mode=self.mode, eps=self.eps)
