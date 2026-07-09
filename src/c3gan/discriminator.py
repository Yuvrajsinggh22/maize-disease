"""
C3GAN Discriminator – PatchGAN with Auxiliary Classifier
=========================================================

This module implements the discriminator component of the C3GAN architecture.
The design follows the dual-head PatchGAN discriminator described in the C3GAN
paper, which extends the standard CycleGAN PatchGAN with an auxiliary
classification branch (inspired by AC-GAN).

Architecture Overview
---------------------
The discriminator has a single shared convolutional backbone that extracts
multi-scale spatial features from the input image. This backbone then feeds
into two independent output heads:

    1. **Adversarial Head (D_src)** – A PatchGAN output that produces a 2-D
       probability map. Each spatial location in this map indicates whether the
       corresponding *N × N receptive-field patch* of the input image looks
       "real" or "fake".

    2. **Auxiliary Classifier Head (D_cls)** – A classification output that
       predicts which disease class the image belongs to (e.g. Common Rust,
       Gray Leaf Spot, Healthy, Northern Leaf Blight).

Why PatchGAN?
-------------
* Standard discriminators produce a single scalar value for the entire image.
  This incentivises the generator to produce globally plausible images but
  often misses local, high-frequency artefacts such as texture inconsistencies.
* PatchGAN evaluates realism at the *patch level*. Each element in the output
  map corresponds to a 70 × 70 receptive-field patch, forcing the generator to
  produce realistic local textures – exactly what we need for disease symptoms
  like lesion borders, spore patterns, and necrotic spots.
* Patch-level discrimination also acts as an implicit texture/style loss,
  complementing the cycle-consistency loss that preserves structure.

Why an Auxiliary Classifier?
----------------------------
* In conditional generation the generator receives a target class label. The
  auxiliary classifier head on the discriminator provides an additional gradient
  signal that penalises the generator if its output does not exhibit the visual
  characteristics of the *correct* disease class.
* This prevents "mode confusion" where the generator produces realistic images
  that belong to the *wrong* class.

Reference
---------
Architecture closely follows:
  - Zhu et al., "Unpaired Image-to-Image Translation using Cycle-Consistent
    Adversarial Networks" (CycleGAN, 2017)
  - Odena et al., "Conditional Image Synthesis with Auxiliary Classifier GANs"
    (AC-GAN, 2017)
  - C3GAN paper: "Real-Time Plant Disease Identification: Fusion of Vision
    Transformer and Conditional Convolutional Network With C3GAN-Based Data
    Augmentation" (IEEE Transactions on AgriFood Electronics, 2024)
"""

import torch
import torch.nn as nn


class Discriminator(nn.Module):
    """
    C3GAN PatchGAN Discriminator with Auxiliary Classifier.

    The network receives a raw image (no class label concatenation on the
    input side) and produces two outputs:

        * ``out_src``  – Patch-level real/fake probability map
          (shape: N × 1 × H' × W').
        * ``out_cls``  – Per-image class logits
          (shape: N × num_classes).

    Parameters
    ----------
    img_channels : int, default=3
        Number of channels in the input image (RGB = 3).
    num_classes : int, default=4
        Number of target disease classes.
    base_filters : int, default=64
        Number of convolutional filters in the first layer. Subsequent layers
        double this value up to a maximum determined by ``n_layers``.
    n_layers : int, default=6
        Total number of convolutional layers in the shared backbone.  The
        first ``n_layers - 2`` layers progressively double the filter count;
        the last two layers keep the filter count constant to refine features
        before the output heads.
    """

    def __init__(
        self,
        img_channels: int = 3,
        num_classes: int = 4,
        base_filters: int = 64,
        n_layers: int = 6,
    ):
        super(Discriminator, self).__init__()

        # ──────────────────────────────────────────────────────────────
        # SHARED BACKBONE
        # ──────────────────────────────────────────────────────────────
        # The backbone is a stack of strided convolutions that
        # progressively downsample the spatial resolution and increase
        # the channel depth.  We use LeakyReLU (slope 0.01) because it
        # avoids the "dying neuron" problem of plain ReLU, which is
        # important in discriminators where gradients must flow
        # backwards to the generator.
        #
        # Layer structure:
        #   Layer 0:  Conv 4×4 s2 + LeakyReLU             (no norm – first layer)
        #   Layer 1:  Conv 4×4 s2 + InstanceNorm + LeakyReLU
        #   Layer 2:  Conv 4×4 s2 + InstanceNorm + LeakyReLU
        #   Layer 3:  Conv 4×4 s2 + InstanceNorm + LeakyReLU
        #   Layer 4:  Conv 4×4 s1 + InstanceNorm + LeakyReLU  (stride=1)
        #   Layer 5:  Conv 4×4 s1 + InstanceNorm + LeakyReLU  (stride=1)
        # ──────────────────────────────────────────────────────────────

        layers = []
        curr_dim = img_channels

        for i in range(n_layers):
            # Determine the output dimension for this layer
            if i == 0:
                out_dim = base_filters
            elif i < (n_layers - 2):
                # Double filters for the first (n_layers - 2) layers
                out_dim = min(curr_dim * 2, base_filters * 8)
            else:
                # Keep filters constant for the last two layers
                out_dim = curr_dim

            # Use stride=2 for the first (n_layers - 2) layers to
            # progressively downsample.  The last two layers use
            # stride=1 to refine features at the current resolution
            # without further spatial reduction.
            stride = 2 if i < (n_layers - 2) else 1

            layers.append(
                nn.Conv2d(
                    curr_dim,
                    out_dim,
                    kernel_size=4,
                    stride=stride,
                    padding=1,
                    bias=False,
                )
            )

            # No normalisation on the very first layer – this is a
            # well-established practice from DCGAN / PatchGAN.
            # Normalising the raw pixel input would destroy the
            # discriminator's ability to reason about absolute colour
            # and intensity, which are critical cues for disease
            # identification.
            if i > 0:
                layers.append(
                    nn.InstanceNorm2d(out_dim, affine=True, track_running_stats=True)
                )

            # LeakyReLU with a negative slope of 0.01 allows a small
            # gradient to flow even for negative activations, which is
            # essential for discriminator training stability.
            layers.append(nn.LeakyReLU(0.01, inplace=True))

            curr_dim = out_dim

        self.backbone = nn.Sequential(*layers)

        # ──────────────────────────────────────────────────────────────
        # OUTPUT HEAD 1 – Adversarial Source (PatchGAN)
        # ──────────────────────────────────────────────────────────────
        # A single 3×3 convolution that maps the backbone's feature map
        # to a 1-channel spatial grid.  Each scalar in this grid
        # represents the discriminator's opinion about whether the
        # corresponding ~70×70 receptive-field patch of the *original*
        # input is real or fake.
        #
        # We do NOT apply a sigmoid here.  The training loop will use
        # either LSGAN (MSE loss on raw logits) or WGAN-GP (no sigmoid
        # needed), both of which operate on unbounded logits.
        # ──────────────────────────────────────────────────────────────
        self.output_src = nn.Conv2d(
            curr_dim, 1, kernel_size=3, stride=1, padding=1, bias=False
        )

        # ──────────────────────────────────────────────────────────────
        # OUTPUT HEAD 2 – Auxiliary Classifier (Domain Classification)
        # ──────────────────────────────────────────────────────────────
        # This head predicts the disease class of the image.  It
        # consists of:
        #   1. A kernel-size-equal-to-spatial-resolution convolution
        #      that collapses the feature map to a 1×1 spatial output,
        #      effectively performing global average pooling followed
        #      by a learned linear projection in a single operation.
        #      Because the spatial size of the backbone output varies
        #      with the input image size, we use adaptive average
        #      pooling to guarantee a fixed 1×1 spatial output before
        #      the linear layer.
        #   2. A fully-connected (linear) layer that maps from the
        #      feature dimension to `num_classes` logits.
        #
        # No softmax is applied; the training loop will use
        # CrossEntropyLoss which expects raw logits.
        # ──────────────────────────────────────────────────────────────
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.output_cls = nn.Linear(curr_dim, num_classes, bias=True)

        # ──────────────────────────────────────────────────────────────
        # Weight Initialisation
        # ──────────────────────────────────────────────────────────────
        self._init_weights()

    # ------------------------------------------------------------------
    # Weight Initialisation
    # ------------------------------------------------------------------
    def _init_weights(self):
        """
        Initialise weights using the strategy from the DCGAN paper:
        Conv layers  → Normal(0, 0.02)
        Linear layers → Normal(0, 0.02)
        BatchNorm/InstanceNorm γ → Normal(1.0, 0.02), β → 0
        """
        for m in self.modules():
            classname = m.__class__.__name__
            if "Conv" in classname:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif "Linear" in classname:
                nn.init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
            elif "Norm" in classname:
                if hasattr(m, "weight") and m.weight is not None:
                    nn.init.normal_(m.weight.data, 1.0, 0.02)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)

    # ------------------------------------------------------------------
    # Forward Pass
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor):
        """
        Forward pass of the C3GAN discriminator.

        Parameters
        ----------
        x : torch.Tensor
            Input image tensor of shape ``(N, img_channels, H, W)``.
            The image should be in the range ``[-1, 1]`` (matching the
            Tanh output of the generator).

        Returns
        -------
        out_src : torch.Tensor
            Patch-level real/fake logits of shape ``(N, 1, H', W')``.
            Each spatial position corresponds to a receptive-field
            patch of the input image.
        out_cls : torch.Tensor
            Class prediction logits of shape ``(N, num_classes)``.
        """
        # Extract shared features through the convolutional backbone
        features = self.backbone(x)

        # --- Adversarial head (patch-level real/fake) ---
        out_src = self.output_src(features)

        # --- Auxiliary classifier head (disease class prediction) ---
        # Adaptive pooling collapses spatial dims to 1×1
        pooled = self.cls_pool(features)           # (N, C, 1, 1)
        pooled = pooled.view(pooled.size(0), -1)   # (N, C)
        out_cls = self.output_cls(pooled)           # (N, num_classes)

        return out_src, out_cls
