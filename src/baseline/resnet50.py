"""
ResNet50 Baseline Model
=======================
Transfer learning with ResNet50 for maize disease classification.
"""

import torch
import torch.nn as nn
from torchvision import models


def get_resnet50(num_classes: int = 4, pretrained: bool = True):
    """Load ResNet50 with a custom classification head."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
