"""
ViT Encoder Module
==================
Vision Transformer encoder for the CondConViT architecture.
"""

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Convert image patches to embeddings."""

    def __init__(self, in_channels: int = 3, patch_size: int = 16,
                 embed_dim: int = 768, img_size: int = 224):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                    # (B, E, H', W')
        x = x.flatten(2).transpose(1, 2)    # (B, N, E)
        return x


class ViTEncoder(nn.Module):
    """Lightweight Vision Transformer encoder."""

    def __init__(self, embed_dim: int = 768, depth: int = 6,
                 num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.encoder(x))
