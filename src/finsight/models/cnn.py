"""PyTorch CNN architectures: 1D-CNN baseline and Custom 2D GAF-CNN."""

from __future__ import annotations

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Conv1DBaseline(nn.Module):
    """Lightweight 1D-CNN operating directly on raw (B, 1, W) daily log-return windows."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        feat = self.features(x)
        pooled = self.pool(feat)
        logits: torch.Tensor = self.classifier(pooled)
        return logits


class CustomGAFCNN(nn.Module):
    """Custom 2D CNN for (B, C, W, W) GAF images preserving >= 7x7 Grad-CAM resolution.

    Spatial progression for W = 30:
        (B, C, 30, 30) -> block1 -> (B, 32, 15, 15)
                       -> block2 -> (B, 64, 7, 7)
                       -> block3 -> (B, 128, 7, 7)  [Grad-CAM target layer]
                       -> GAP    -> (B, 128) -> MLP -> (B, num_classes)
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        # Keep 7x7 spatial resolution on 30x30 inputs so Grad-CAM heatmaps remain interpretable
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=min(0.2, dropout)),
            nn.Linear(64, num_classes),
        )

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the final convolutional block used for Grad-CAM visualization."""
        return self.block3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        logits: torch.Tensor = self.classifier(x)
        return logits
