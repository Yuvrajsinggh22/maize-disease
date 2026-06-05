"""
CASSE Module – Channel & Spatial Squeeze-Excitation
===================================================
Attention mechanism for the CondConViT architecture.
"""

import torch
import torch.nn as nn


class CASSE(nn.Module):
    """Channel and Spatial Squeeze-Excitation block."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # Channel Squeeze-Excitation
        self.channel_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )
        # Spatial Squeeze-Excitation
        self.spatial_se = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        cse = self.channel_se(x).unsqueeze(-1).unsqueeze(-1)
        # Spatial attention
        sse = self.spatial_se(x)
        return x * cse + x * sse
