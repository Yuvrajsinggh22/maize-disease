"""
MobileNetV2 Baseline Model
==========================
Transfer learning with MobileNetV2 for maize disease classification.
"""

import torch
import torch.nn as nn
from torchvision import models


def get_mobilenetv2(num_classes: int = 4, pretrained: bool = True):
    """Load MobileNetV2 with a custom classification head."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model
