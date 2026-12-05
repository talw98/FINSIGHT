"""Self-contained CIFAR-stem ResNet-18 adapted for 30x30 GAF images and 8x8 Grad-CAM."""

from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    """Standard ResNet-18 two-layer residual block."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        result: torch.Tensor = self.relu(out + identity)
        return result


class CIFARResNet18(nn.Module):
    """18-layer ResNet with a 3x3 stride=1 CIFAR stem and stride=1 layer4 for 8x8 Grad-CAM.

    Spatial progression for 30x30 GAF inputs (with ``base_channels=32``):
        (B, C, 30, 30) -> stem   -> (B, 32, 30, 30)
                       -> layer1 -> (B, 32, 30, 30)
                       -> layer2 -> (B, 64, 15, 15)
                       -> layer3 -> (B, 128, 8, 8)
                       -> layer4 -> (B, 256, 8, 8)   [Grad-CAM target layer]
                       -> GAP    -> Dropout -> Linear(256, num_classes)
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if base_channels < 8:
            raise ValueError(f"base_channels must be >= 8, got {base_channels}")

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_stage(c1, c1, num_blocks=2, stride=1)
        self.layer2 = self._make_stage(c1, c2, num_blocks=2, stride=2)
        self.layer3 = self._make_stage(c2, c3, num_blocks=2, stride=2)
        # Keep stride=1 on layer4 so 30x30 inputs retain an 8x8 Grad-CAM feature map
        self.layer4 = self._make_stage(c3, c4, num_blocks=2, stride=1)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c4, num_classes),
        )

        self._init_weights()

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        blocks: list[nn.Module] = [BasicBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, num_blocks):
            blocks.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return layer4 (8x8 spatial map on 30x30 inputs) for Grad-CAM."""
        return self.layer4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        logits: torch.Tensor = self.classifier(x)
        return logits


class HybridCIFARResNet18(nn.Module):
    """Multimodal fusion: compact CIFAR-ResNet-18 visual branch + 22 in-window tabular features.

    Preserves the exact 8x8 Grad-CAM feature map at ``self.layer4`` on 30x30 GAF inputs while
    fusing standardized tabular volatility/momentum features right before the linear head.
    """

    def __init__(
        self,
        in_channels: int = 4,
        tabular_dim: int = 22,
        num_classes: int = 2,
        base_channels: int = 16,
        tabular_hidden: int = 32,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if base_channels < 8:
            raise ValueError(f"base_channels must be >= 8, got {base_channels}")
        if tabular_dim < 1:
            raise ValueError(f"tabular_dim must be >= 1, got {tabular_dim}")

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = CIFARResNet18._make_stage(c1, c1, num_blocks=2, stride=1)
        self.layer2 = CIFARResNet18._make_stage(c1, c2, num_blocks=2, stride=2)
        self.layer3 = CIFARResNet18._make_stage(c2, c3, num_blocks=2, stride=2)
        self.layer4 = CIFARResNet18._make_stage(c3, c4, num_blocks=2, stride=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.visual_norm = nn.LayerNorm(c4)

        self.tabular_branch = nn.Sequential(
            nn.Linear(tabular_dim, tabular_hidden),
            nn.LayerNorm(tabular_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.fusion_head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(c4 + tabular_hidden, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return visual layer4 (8x8 spatial map on 30x30 inputs) for Grad-CAM."""
        return self.layer4

    def forward(self, x_gaf: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        v = self.stem(x_gaf)
        v = self.layer1(v)
        v = self.layer2(v)
        v = self.layer3(v)
        v = self.layer4(v)
        v = self.pool(v).flatten(1)
        v = self.visual_norm(v)

        t = self.tabular_branch(x_tab)
        fused = torch.cat([v, t], dim=1)
        logits: torch.Tensor = self.fusion_head(fused)
        return logits
