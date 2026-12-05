"""Models subpackage (baselines, 1D-CNN, Custom 2D GAF-CNN, CIFAR-stem ResNet-18)."""

from finsight.models.baselines import (
    LightGBMBaseline,
    LogisticRegressionBaseline,
    MajorityBaseline,
)
from finsight.models.cnn import Conv1DBaseline, CustomGAFCNN, count_parameters
from finsight.models.resnet import CIFARResNet18, HybridCIFARResNet18

__all__ = [
    "CIFARResNet18",
    "Conv1DBaseline",
    "CustomGAFCNN",
    "HybridCIFARResNet18",
    "LightGBMBaseline",
    "LogisticRegressionBaseline",
    "MajorityBaseline",
    "count_parameters",
]
