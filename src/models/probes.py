"""ResNet-18 classifiers for CAMELYON17 hospital probing and tumor prediction."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class HospitalProbe(nn.Module):
    """ResNet-18 classifier for predicting CAMELYON17 hospital/center."""

    def __init__(self, num_centers: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.encoder = resnet18(weights=weights)
        in_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(in_features, num_centers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class TumorClassifier(nn.Module):
    """ResNet-18 binary classifier for CAMELYON17 tumor prediction (ERM)."""

    def __init__(self, num_classes: int = 2, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.encoder = resnet18(weights=weights)
        in_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
