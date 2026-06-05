"""
EfficientNet-B0 Baseline Model
==============================
Transfer learning with EfficientNet-B0 for maize disease classification.
"""

import torch
import torch.nn as nn
from torchvision import models


def get_efficientnetb0(num_classes: int = 4, pretrained: bool = True):
    """Load EfficientNet-B0 with a custom classification head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
