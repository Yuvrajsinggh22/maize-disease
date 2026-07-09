"""
CondConViT – Conditional Convolutional Vision Transformer
=========================================================
Hybrid CNN-ViT architecture with CASSE attention and
Conditional Inception modules for maize disease classification.

Architecture Overview
---------------------
1. Stem: Standard convolutional stem for initial feature extraction
2. Stage 1: CInception module for multi-scale feature extraction + CASSE attention
3. Stage 2: CInception module (deeper) + CASSE attention + downsampling
4. Stage 3: Patch embedding + ViT Transformer encoder for global context
5. Classification head: Global average pooling + MLP

Reference
---------
"Real-Time Plant Disease Identification: Fusion of Vision Transformer
and Conditional Convolutional Network With C3GAN-Based Data Augmentation"
(IEEE Transactions on AgriFood Electronics, 2024)
"""

import torch
import torch.nn as nn

from src.modules.casse import CASSE
from src.modules.c_inception import CInception
from src.modules.vit_encoder import PatchEmbedding, ViTEncoder


class CondConViT(nn.Module):
    """
    Conditional Convolutional Vision Transformer.

    A hybrid CNN-ViT model that combines:
    - Conditional Inception modules for multi-scale local feature extraction
    - CASSE (Channel & Spatial Squeeze-Excitation) attention blocks
    - Vision Transformer encoder for global context modeling

    Parameters
    ----------
    num_classes : int
        Number of output classes (4 for maize diseases).
    img_size : int
        Input image spatial resolution.
    embed_dim : int
        Embedding dimension for the ViT encoder.
    vit_depth : int
        Number of transformer encoder layers.
    vit_heads : int
        Number of attention heads in the transformer.
    dropout : float
        Dropout rate for the classification head.
    """

    def __init__(
        self,
        num_classes: int = 4,
        img_size: int = 224,
        embed_dim: int = 256,
        vit_depth: int = 4,
        vit_heads: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.img_size = img_size

        # ── Stage 0: Convolutional Stem ──────────────────────────────
        # Extract low-level features (edges, textures, colours)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        # After stem: (B, 64, H/2, W/2) = (B, 64, 112, 112) for 224x224 input

        # ── Stage 1: CInception + CASSE ──────────────────────────────
        self.inception1 = CInception(in_channels=64, out_channels=128)
        self.casse1 = CASSE(channels=128, reduction=16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # After: (B, 128, 56, 56)

        # ── Stage 2: CInception + CASSE ──────────────────────────────
        self.inception2 = CInception(in_channels=128, out_channels=256)
        self.casse2 = CASSE(channels=256, reduction=16)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        # After: (B, 256, 28, 28)

        # ── Stage 3: Projection + ViT Encoder ────────────────────────
        # Project CNN features to patch embeddings for the transformer
        vit_input_size = img_size // 8  # 224 / 8 = 28
        patch_size = 4  # Each 4x4 region becomes a token
        num_patches = (vit_input_size // patch_size) ** 2  # 7*7 = 49 tokens

        self.patch_embed = nn.Conv2d(
            256, embed_dim,
            kernel_size=patch_size, stride=patch_size, bias=False
        )
        # After: (B, embed_dim, 7, 7) -> flatten -> (B, 49, embed_dim)

        # Learnable positional embeddings + CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        # Transformer encoder
        self.vit_encoder = ViTEncoder(
            embed_dim=embed_dim,
            depth=vit_depth,
            num_heads=vit_heads,
            mlp_ratio=4.0,
        )

        # ── Classification Head ──────────────────────────────────────
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(p=dropout),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize positional embeddings and CLS token."""
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : Tensor
            Input images of shape (B, 3, H, W).

        Returns
        -------
        logits : Tensor
            Class logits of shape (B, num_classes).
        """
        B = x.size(0)

        # Stage 0: Convolutional stem
        x = self.stem(x)

        # Stage 1: CInception + CASSE + Pooling
        x = self.inception1(x)
        x = self.casse1(x)
        x = self.pool1(x)

        # Stage 2: CInception + CASSE + Pooling
        x = self.inception2(x)
        x = self.casse2(x)
        x = self.pool2(x)

        # Stage 3: Patch embedding -> ViT
        x = self.patch_embed(x)                        # (B, embed_dim, H', W')
        x = x.flatten(2).transpose(1, 2)               # (B, num_patches, embed_dim)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)   # (B, 1, embed_dim)
        x = torch.cat([cls_tokens, x], dim=1)           # (B, num_patches+1, embed_dim)

        # Add positional embeddings
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Transformer encoder
        x = self.vit_encoder(x)

        # Classification: use CLS token output
        cls_output = x[:, 0]  # (B, embed_dim)
        logits = self.head(cls_output)

        return logits
