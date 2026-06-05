"""
DenseNet121 Baseline Model
==========================
Transfer learning with DenseNet121 for maize disease classification.
"""

import torch
import torch.nn as nn
from torchvision import models


def get_densenet121(num_classes: int = 4, pretrained: bool = True):
    """Load DenseNet121 with a custom classification head."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model
