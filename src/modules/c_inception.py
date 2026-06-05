"""
Conditional Inception Module
============================
Multi-scale feature extraction module for CondConViT.
"""

import torch
import torch.nn as nn


class CInception(nn.Module):
    """Conditional Inception block with multi-scale convolutions."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        mid = out_channels // 4

        self.branch1x1 = nn.Conv2d(in_channels, mid, kernel_size=1)
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1),
        )
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1),
            nn.Conv2d(mid, mid, kernel_size=5, padding=2),
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, mid, kernel_size=1),
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branches = [
            self.branch1x1(x),
            self.branch3x3(x),
            self.branch5x5(x),
            self.branch_pool(x),
        ]
        out = torch.cat(branches, dim=1)
        return self.relu(self.bn(out))
