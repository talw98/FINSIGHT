"""Thread-safe 8x8 Grad-CAM and headless PNG rendering strictly bound to @research-vision."""

from __future__ import annotations

import base64
import io
import threading
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TEMPORAL_ORIENTATION_NOTE = (
    "Top-left (0, 0) = oldest timestep in window; bottom-right (W-1, W-1) = most recent timestep."
)


@runtime_checkable
class SupportsGradCAMTargetLayer(Protocol):
    """Protocol for PyTorch models exposing a canonical Grad-CAM target layer."""

    def get_gradcam_target_layer(self) -> nn.Module: ...


@dataclass(frozen=True)
class GradCAMResult:
    """Faithful Grad-CAM output strictly bound to the vision model's own prediction."""

    raw_cam_8x8: np.ndarray  # shape: (H_f, W_f), e.g. (8, 8), float32 in [0, 1]
    heatmap: np.ndarray  # upsampled to (W, W), e.g. (30, 30), float32 in [0, 1]
    target_class: int
    predicted_class: int
    probability_positive: float
    raw_logits: tuple[float, float]
    calibrated_logits: tuple[float, float]
    temperature: float
    decision_threshold: float
    temporal_orientation: str = TEMPORAL_ORIENTATION_NOTE


class ThreadSafeGradCAM:
    """Thread-safe Grad-CAM engine for ``CIFARResNet18.layer4`` (8x8 spatial map on 30x30 GAF).

    Uses a dedicated ``threading.Lock`` around hook registration, forward/backward passes,
    and cleanup inside a ``try/finally`` block so concurrent FastAPI worker threads never
    corrupt shared activations/gradients or leak PyTorch hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_layer: nn.Module | None = None,
        temperature: float = 1.0,
        decision_threshold: float = 0.5,
    ) -> None:
        if temperature <= 0.0 or not np.isfinite(temperature):
            raise ValueError(f"temperature must be finite positive, got {temperature}")
        if not (0.0 < decision_threshold < 1.0):
            raise ValueError(f"decision_threshold must be in (0, 1), got {decision_threshold}")

        self.model = model
        if target_layer is not None:
            self.target_layer = target_layer
        elif isinstance(model, SupportsGradCAMTargetLayer):
            layer = model.get_gradcam_target_layer()
            if not isinstance(layer, nn.Module):
                raise TypeError("get_gradcam_target_layer() did not return an nn.Module")
            self.target_layer = layer
        else:
            raise ValueError(
                "target_layer must be provided when model has no get_gradcam_target_layer()"
            )

        self.temperature = float(temperature)
        self.decision_threshold = float(decision_threshold)
        self._lock = threading.Lock()

    def predict_only(self, input_tensor: torch.Tensor) -> dict[str, Any]:
        """Thread-safe forward-only calibrated inference without backward pass."""
        x = self._prepare_input(input_tensor)
        with self._lock, torch.inference_mode():
            self.model.eval()
            raw_logits = self.model(x)
            cal_logits = raw_logits / self.temperature
            probs = F.softmax(cal_logits, dim=-1)
            prob_pos = float(probs[0, 1].item())
            pred_class = 1 if prob_pos >= self.decision_threshold else 0
            return {
                "predicted_class": pred_class,
                "probability_positive": prob_pos,
                "raw_logits": (float(raw_logits[0, 0].item()), float(raw_logits[0, 1].item())),
                "calibrated_logits": (
                    float(cal_logits[0, 0].item()),
                    float(cal_logits[0, 1].item()),
                ),
            }

    def compute(
        self,
        input_tensor: torch.Tensor,
        *,
        target_class: int | None = None,
    ) -> GradCAMResult:
        """Run thread-safe calibrated vision inference + Grad-CAM on ``target_layer``.

        The Grad-CAM attribution is strictly computed from ``self.model``'s own logits
        (never from an external tabular model).
        """
        if target_class is not None and target_class not in (0, 1):
            raise ValueError(f"target_class must be None, 0, or 1; got {target_class}")

        x = self._prepare_input(input_tensor)
        input_h, input_w = int(x.shape[-2]), int(x.shape[-1])

        with self._lock:
            captured_acts: list[torch.Tensor] = []
            captured_grads: list[torch.Tensor] = []

            def _forward_hook(
                _module: nn.Module,
                _inp: tuple[torch.Tensor, ...],
                output: torch.Tensor,
            ) -> None:
                captured_acts.append(output.detach())

            def _backward_hook(
                _module: nn.Module,
                _grad_in: tuple[torch.Tensor, ...] | torch.Tensor,
                grad_out: tuple[torch.Tensor, ...] | torch.Tensor,
            ) -> None:
                if isinstance(grad_out, tuple):
                    if grad_out and grad_out[0] is not None:
                        captured_grads.append(grad_out[0].detach())
                elif grad_out is not None:
                    captured_grads.append(grad_out.detach())

            fwd_handle = self.target_layer.register_forward_hook(_forward_hook)
            bwd_handle = self.target_layer.register_full_backward_hook(_backward_hook)

            try:
                self.model.eval()
                self.model.zero_grad(set_to_none=True)

                with torch.enable_grad():
                    x_grad = x.detach().clone().requires_grad_(True)
                    raw_logits = self.model(x_grad)
                    cal_logits = raw_logits / self.temperature
                    probs = F.softmax(cal_logits, dim=-1)

                    prob_pos = float(probs[0, 1].item())
                    pred_class = 1 if prob_pos >= self.decision_threshold else 0
                    cam_class = pred_class if target_class is None else target_class

                    score = raw_logits[0, cam_class]
                    score.backward()

                if not captured_acts or not captured_grads:
                    raise RuntimeError(
                        "Grad-CAM hooks failed to capture activations or gradients on target_layer"
                    )

                acts = captured_acts[-1]  # (1, C, H_f, W_f)
                grads = captured_grads[-1]  # (1, C, H_f, W_f)

                # Channel weights via global average pooling over spatial dims
                weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
                cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (1, 1, H_f, W_f)

                raw_cam = cam[0, 0]
                max_val = float(raw_cam.max().item())
                if max_val > 1e-12 and np.isfinite(max_val):
                    raw_cam_norm = (raw_cam / max_val).clamp(0.0, 1.0)
                else:
                    raw_cam_norm = torch.zeros_like(raw_cam)

                upsampled = F.interpolate(
                    raw_cam_norm.unsqueeze(0).unsqueeze(0),
                    size=(input_h, input_w),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].clamp(0.0, 1.0)

                raw_cam_np = raw_cam_norm.cpu().numpy().astype(np.float32)
                heatmap_np = upsampled.cpu().numpy().astype(np.float32)

                return GradCAMResult(
                    raw_cam_8x8=raw_cam_np,
                    heatmap=heatmap_np,
                    target_class=cam_class,
                    predicted_class=pred_class,
                    probability_positive=prob_pos,
                    raw_logits=(
                        float(raw_logits[0, 0].detach().item()),
                        float(raw_logits[0, 1].detach().item()),
                    ),
                    calibrated_logits=(
                        float(cal_logits[0, 0].detach().item()),
                        float(cal_logits[0, 1].detach().item()),
                    ),
                    temperature=self.temperature,
                    decision_threshold=self.decision_threshold,
                )
            finally:
                fwd_handle.remove()
                bwd_handle.remove()
                self.model.zero_grad(set_to_none=True)

    def _prepare_input(self, input_tensor: torch.Tensor) -> torch.Tensor:
        if input_tensor.ndim == 3:
            x = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4:
            if input_tensor.shape[0] != 1:
                raise ValueError(
                    f"Grad-CAM expects batch size 1, got shape {tuple(input_tensor.shape)}"
                )
            x = input_tensor
        else:
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (1, C, H, W) tensor, got {tuple(input_tensor.shape)}"
            )

        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf values")

        param = next(self.model.parameters(), None)
        if param is not None:
            x = x.to(device=param.device, dtype=param.dtype)
        return x


def render_gradcam_overlay_base64(
    gaf_image: np.ndarray,
    heatmap: np.ndarray,
    *,
    base_channel: int = 0,
    title: str | None = None,
    alpha: float = 0.50,
) -> str:
    """Render a thread-safe PNG overlay of the GAF base channel + Grad-CAM heatmap as base64.

    Uses matplotlib's object-oriented ``Figure`` + ``FigureCanvasAgg`` (never global ``pyplot``)
    so concurrent FastAPI rendering threads remain completely isolated.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    gaf_arr = np.asarray(gaf_image, dtype=np.float32)
    if gaf_arr.ndim == 4:
        gaf_arr = gaf_arr[0]
    if gaf_arr.ndim == 3:
        if not (0 <= base_channel < gaf_arr.shape[0]):
            raise ValueError(f"base_channel={base_channel} out of range for shape {gaf_arr.shape}")
        base_2d = gaf_arr[base_channel]
    elif gaf_arr.ndim == 2:
        base_2d = gaf_arr
    else:
        raise ValueError(f"Expected 2D/3D/4D gaf_image, got shape {gaf_arr.shape}")

    cam_2d = np.asarray(heatmap, dtype=np.float32)
    if cam_2d.shape != base_2d.shape:
        raise ValueError(f"heatmap shape {cam_2d.shape} != base GAF shape {base_2d.shape}")

    width = base_2d.shape[0]
    fig = Figure(figsize=(4.2, 4.0), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    ax.imshow(base_2d, cmap="gray", origin="upper", vmin=-1.0, vmax=1.0)
    im = ax.imshow(cam_2d, cmap="inferno", origin="upper", alpha=alpha, vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Grad-CAM Importance")

    tick_pos = [0, width - 1]
    tick_labels = [f"t-{width - 1}\n(oldest)", "t\n(recent)"]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, fontsize=8)
    ax.set_yticks(tick_pos)
    ax.set_yticklabels(tick_labels, fontsize=8)
    ax.set_title(title or "ResNet-18 Grad-CAM (layer4 8x8 -> 30x30)", fontsize=9)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def render_gaf_channels_base64(
    gaf_image: np.ndarray,
    *,
    channel_names: tuple[str, ...] | None = None,
) -> str:
    """Render all channels of a GAF image side-by-side as a thread-safe base64 PNG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    arr = np.asarray(gaf_image, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D GAF array, got shape {arr.shape}")

    n_channels = arr.shape[0]
    default_names = ("GASF", "GADF", "Log-Magnitude", "Downside Shock")
    names = channel_names or default_names[:n_channels]

    fig = Figure(figsize=(3.2 * n_channels, 3.2), dpi=110)
    FigureCanvasAgg(fig)
    for idx in range(n_channels):
        ax = fig.add_subplot(1, n_channels, idx + 1)
        cmap = "coolwarm" if idx < 2 else "magma"
        ax.imshow(arr[idx], cmap=cmap, origin="upper")
        ax.set_title(names[idx] if idx < len(names) else f"Ch {idx}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")
