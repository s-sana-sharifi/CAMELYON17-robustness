import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class HospitalProbe(nn.Module):
    def __init__(self, num_centers=5, pretrained=True):
        super().__init__()
        if pretrained:
            w = ResNet18_Weights.DEFAULT
        else:
            w = None
        self.encoder = resnet18(weights=w)
        in_dim = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(in_dim, num_centers)

    def forward(self, x):
        return self.encoder(x)


class TumorClassifier(nn.Module):
    # start from scratch by defualt for H2
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.encoder = resnet18(weights=weights)
        n_in = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(n_in, num_classes)

    def forward(self, x):
        out = self.encoder(x)
        return out