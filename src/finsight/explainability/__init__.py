"""Faithful explainability for @production (white-box LogReg) and @research-vision (Grad-CAM)."""

from finsight.explainability.attributions import (
    FeatureContribution,
    LinearAttributionResult,
    compute_logistic_attributions,
)
from finsight.explainability.gradcam import (
    TEMPORAL_ORIENTATION_NOTE,
    GradCAMResult,
    ThreadSafeGradCAM,
    render_gaf_channels_base64,
    render_gradcam_overlay_base64,
)

__all__ = [
    "TEMPORAL_ORIENTATION_NOTE",
    "FeatureContribution",
    "GradCAMResult",
    "LinearAttributionResult",
    "ThreadSafeGradCAM",
    "compute_logistic_attributions",
    "render_gaf_channels_base64",
    "render_gradcam_overlay_base64",
]
