"""
C3GAN Discriminator
===================
Discriminator network with class-conditional projection.
"""

import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """Class-conditional discriminator for maize leaf images."""

    def __init__(self, num_classes: int = 4, img_channels: int = 3):
        super().__init__()
        # TODO: implement discriminator architecture

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # TODO: implement forward pass
        raise NotImplementedError
