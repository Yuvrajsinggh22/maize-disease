"""
C3GAN Loss Functions
====================

This module implements every loss function required to train the C3GAN
Generator and Discriminator.  The design follows the StarGAN / CycleGAN
formulation that the C3GAN paper builds upon.

Loss Lineage
------------
+------------------+----------------------------+---------------------------+
| Loss             | Originating Architecture   | Role in C3GAN             |
+==================+============================+===========================+
| Adversarial      | GAN (Goodfellow 2014)      | Realism of generated      |
|                  | — LSGAN variant (Mao 2017) | images (patch-level)      |
+------------------+----------------------------+---------------------------+
| Classification   | AC-GAN (Odena 2017) /      | Correct disease category  |
|                  | StarGAN (Choi 2018)        | in generated images       |
+------------------+----------------------------+---------------------------+
| Reconstruction   | CycleGAN (Zhu 2017) /      | Preserve leaf structure   |
| (Cycle)          | StarGAN (Choi 2018)        | during translation        |
+------------------+----------------------------+---------------------------+
| Identity         | CycleGAN (Zhu 2017)        | Preserve colour when      |
|                  |                            | target == source domain   |
+------------------+----------------------------+---------------------------+

Mathematical Summary
--------------------
See the class-level and function-level docstrings for the full formulation
of each loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# 1. Adversarial Loss  (LSGAN — Least Squares GAN)
# ======================================================================

class AdversarialLoss(nn.Module):
    """
    Least-Squares Adversarial Loss (LSGAN).

    Mathematical Formulation
    ------------------------
    Unlike the original GAN's binary cross-entropy, LSGAN uses the
    mean-squared error between the discriminator's output and a target
    label (1 for real, 0 for fake)::

        L_adv_D = 0.5 * E[(D(x_real) - 1)²] + 0.5 * E[D(x_fake)²]
        L_adv_G = 0.5 * E[(D(G(x, c_trg)) - 1)²]

    Why LSGAN?
    ----------
    * **Training stability**: MSE produces smooth, non-saturating
      gradients everywhere (unlike BCE which saturates when the
      discriminator is confident), preventing vanishing gradients in
      the generator.
    * **Higher quality outputs**: The quadratic penalty pushes fake
      samples towards the decision boundary rather than just past it,
      resulting in sharper textures — critical for disease symptoms
      like rust pustules and necrotic borders.
    * **No log(0) instability**: MSE never encounters undefined
      logarithms, removing a common source of NaN during training.

    Why it is needed for disease image generation
    ----------------------------------------------
    Without adversarial loss, the generator has no incentive to produce
    realistic images.  The patch-level LSGAN loss applied to our
    PatchGAN discriminator forces the generator to synthesize
    locally-realistic disease textures.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        prediction: torch.Tensor,
        is_real: bool,
    ) -> torch.Tensor:
        """
        Compute the LSGAN adversarial loss.

        Parameters
        ----------
        prediction : Tensor
            Raw logits from the discriminator's adversarial head
            (``out_src``).  Shape: ``(N, 1, H', W')``.
        is_real : bool
            If ``True``, compute the loss against target = 1 (real).
            If ``False``, compute the loss against target = 0 (fake).

        Returns
        -------
        loss : Tensor
            Scalar MSE loss.
        """
        if is_real:
            target = torch.ones_like(prediction)
        else:
            target = torch.zeros_like(prediction)

        return F.mse_loss(prediction, target)


# ======================================================================
# 2. Classification Loss  (Auxiliary Classifier — Cross-Entropy)
# ======================================================================

class ClassificationLoss(nn.Module):
    """
    Domain / Category Classification Loss.

    Mathematical Formulation
    ------------------------
    Standard cross-entropy between the discriminator's auxiliary
    classifier output and the ground-truth (or target) class label::

        L_cls_real = E[-log D_cls(c_org | x_real)]
        L_cls_fake = E[-log D_cls(c_trg | G(x_real, c_trg))]

    * ``L_cls_real`` trains the **Discriminator** to correctly classify
      real images into their true disease class.
    * ``L_cls_fake`` trains the **Generator** so that generated images
      are classified as the intended target disease class.

    Origin
    ------
    Derived from AC-GAN (Odena et al., 2017) and adopted by StarGAN
    (Choi et al., 2018).  The C3GAN paper uses this to enforce
    category-consistent generation — the "CC" in C3GAN.

    Why it is needed
    ----------------
    Without classification loss the generator can produce realistic
    leaves but of the *wrong* disease.  For example, it might generate
    a healthy-looking leaf when asked for Northern Leaf Blight.  This
    loss provides an explicit gradient signal that penalises category
    errors, ensuring each generated image exhibits the visual symptoms
    specific to its target class.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        cls_logits: torch.Tensor,
        class_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        cls_logits : Tensor
            Raw class logits from the discriminator's auxiliary head
            (``out_cls``).  Shape: ``(N, num_classes)``.
        class_labels : Tensor
            Ground-truth integer class indices.  Shape: ``(N,)``.
            dtype: ``torch.long``.

        Returns
        -------
        loss : Tensor
            Scalar cross-entropy loss.
        """
        return F.cross_entropy(cls_logits, class_labels)


# ======================================================================
# 3. Reconstruction / Cycle-Consistency Loss
# ======================================================================

class ReconstructionLoss(nn.Module):
    """
    Cycle-Consistency (Reconstruction) Loss.

    Mathematical Formulation
    ------------------------
    Given an image x from class c_org and a target class c_trg::

        x_fake = G(x, c_trg)           # translate to target domain
        x_rec  = G(x_fake, c_org)      # translate back to original domain
        L_rec  = E[|x - x_rec|₁]       # L1 reconstruction error

    Origin
    ------
    Introduced by CycleGAN (Zhu et al., 2017) and adopted by both
    StarGAN and C3GAN.  This is the "Cyclic Consistent" part of
    C3GAN's name.

    Why L1 instead of L2?
    ---------------------
    L1 (mean absolute error) produces sharper reconstructions than L2
    (MSE).  L2 penalises large errors quadratically, which encourages
    the network to hedge by outputting blurry averages.  L1 treats all
    errors linearly, preserving crisp edges and fine disease textures.

    Why it is needed
    ----------------
    Without cycle consistency the generator is free to map *any* input
    to *any* output in the target domain — it could ignore the input
    image entirely.  The reconstruction loss forces the generator to
    preserve the underlying leaf structure (shape, vein pattern,
    background) while only modifying the disease-relevant features
    (lesion colour, spot distribution, rust texture).  This is
    essential because our goal is data augmentation: generated images
    must look like plausible variations of real leaves, not random
    hallucinations.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        real_images: torch.Tensor,
        reconstructed_images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        real_images : Tensor
            Original input images.  Shape: ``(N, 3, H, W)``.
        reconstructed_images : Tensor
            Cycle-reconstructed images ``G(G(x, c_trg), c_org)``.
            Shape: ``(N, 3, H, W)``.

        Returns
        -------
        loss : Tensor
            Scalar L1 loss.
        """
        return F.l1_loss(real_images, reconstructed_images)


# ======================================================================
# 4. Identity Loss
# ======================================================================

class IdentityLoss(nn.Module):
    """
    Identity-Preserving Loss.

    Mathematical Formulation
    ------------------------
    When the target domain equals the source domain the generator
    should act as an identity function::

        L_idt = E[|G(x, c_org) - x|₁]

    Origin
    ------
    Introduced in CycleGAN (Zhu et al., 2017) as a regulariser for
    colour preservation.

    Why it is needed
    ----------------
    Without identity loss the generator may unnecessarily alter the
    colour palette of images even when no domain change is requested.
    For disease images this is particularly harmful: a healthy leaf
    fed with target label "healthy" should emerge unchanged.  Identity
    loss prevents the generator from introducing artificial colour
    shifts that would reduce the fidelity of augmented samples.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        real_images: torch.Tensor,
        identity_images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        real_images : Tensor
            Original input images.  Shape: ``(N, 3, H, W)``.
        identity_images : Tensor
            Generator output when target label == source label,
            i.e. ``G(x, c_org)``.  Shape: ``(N, 3, H, W)``.

        Returns
        -------
        loss : Tensor
            Scalar L1 loss.
        """
        return F.l1_loss(real_images, identity_images)


# ======================================================================
# 5 & 6.  Combined Loss Calculators
# ======================================================================

class C3GANLoss:
    """
    Combines all individual losses into the total Generator and
    Discriminator objectives used during training.

    Hyperparameters (lambda weights)
    --------------------------------
    The total loss is a weighted sum.  Default values follow the
    StarGAN / C3GAN convention::

        λ_cls = 1.0     classification weight
        λ_rec = 10.0    reconstruction (cycle) weight
        λ_idt = 5.0     identity weight  (optional, can be 0)

    Total Generator Objective
    -------------------------
    ::

        L_G = L_adv_fake                         # fool discriminator
            + λ_cls · L_cls_fake                  # correct target class
            + λ_rec · L_rec                       # cycle consistency
            + λ_idt · L_idt                       # identity preservation

    Total Discriminator Objective
    -----------------------------
    ::

        L_D = L_adv_real + L_adv_fake             # distinguish real/fake
            + λ_cls · L_cls_real                   # classify real images

    The discriminator does NOT receive gradients from reconstruction,
    identity, or fake-classification losses — those are generator-only
    objectives.

    Parameters
    ----------
    lambda_cls : float
        Weight for the classification loss.
    lambda_rec : float
        Weight for the reconstruction (cycle-consistency) loss.
    lambda_idt : float
        Weight for the identity loss.  Set to ``0.0`` to disable.
    """

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_rec: float = 10.0,
        lambda_idt: float = 5.0,
    ):
        self.lambda_cls = lambda_cls
        self.lambda_rec = lambda_rec
        self.lambda_idt = lambda_idt

        # Instantiate individual loss modules
        self.adversarial = AdversarialLoss()
        self.classification = ClassificationLoss()
        self.reconstruction = ReconstructionLoss()
        self.identity = IdentityLoss()

    # ------------------------------------------------------------------
    # Discriminator Loss
    # ------------------------------------------------------------------
    def discriminator_loss(
        self,
        out_src_real: torch.Tensor,
        out_src_fake: torch.Tensor,
        out_cls_real: torch.Tensor,
        real_labels: torch.Tensor,
    ) -> dict:
        """
        Compute the total discriminator loss.

        Parameters
        ----------
        out_src_real : Tensor
            Adversarial head output for real images.
        out_src_fake : Tensor
            Adversarial head output for fake (generated) images.
            **Must be detached** from the generator graph.
        out_cls_real : Tensor
            Classification head output for real images.
        real_labels : Tensor
            Integer class labels for the real images.

        Returns
        -------
        losses : dict
            ``"total"``     – scalar total loss for backward().
            ``"adv_real"``  – adversarial loss on real images.
            ``"adv_fake"``  – adversarial loss on fake images.
            ``"cls_real"``  – classification loss on real images.
        """
        # Adversarial: real images should be classified as 1
        loss_adv_real = self.adversarial(out_src_real, is_real=True)

        # Adversarial: fake images should be classified as 0
        loss_adv_fake = self.adversarial(out_src_fake, is_real=False)

        # Classification: discriminator must correctly classify real images
        loss_cls_real = self.classification(out_cls_real, real_labels)

        # Total discriminator loss
        loss_total = (
            loss_adv_real
            + loss_adv_fake
            + self.lambda_cls * loss_cls_real
        )

        return {
            "total": loss_total,
            "adv_real": loss_adv_real.item(),
            "adv_fake": loss_adv_fake.item(),
            "cls_real": loss_cls_real.item(),
        }

    # ------------------------------------------------------------------
    # Generator Loss
    # ------------------------------------------------------------------
    def generator_loss(
        self,
        out_src_fake: torch.Tensor,
        out_cls_fake: torch.Tensor,
        target_labels: torch.Tensor,
        real_images: torch.Tensor,
        reconstructed_images: torch.Tensor,
        identity_images: torch.Tensor = None,
    ) -> dict:
        """
        Compute the total generator loss.

        Parameters
        ----------
        out_src_fake : Tensor
            Adversarial head output for fake images (through the
            discriminator, **with** generator gradients).
        out_cls_fake : Tensor
            Classification head output for fake images.
        target_labels : Tensor
            Target class indices that the generator was asked to
            produce.
        real_images : Tensor
            Original input images.
        reconstructed_images : Tensor
            Cycle-reconstructed images ``G(G(x, c_trg), c_org)``.
        identity_images : Tensor or None
            Identity output ``G(x, c_org)``.  Pass ``None`` to skip
            identity loss (equivalent to ``lambda_idt = 0``).

        Returns
        -------
        losses : dict
            ``"total"``     – scalar total loss for backward().
            ``"adv_fake"``  – adversarial loss (fool discriminator).
            ``"cls_fake"``  – classification loss on fakes.
            ``"rec"``       – reconstruction (cycle) loss.
            ``"idt"``       – identity loss (0 if skipped).
        """
        # Adversarial: generator wants fakes classified as real (1)
        loss_adv_fake = self.adversarial(out_src_fake, is_real=True)

        # Classification: fakes must be classified as the target class
        loss_cls_fake = self.classification(out_cls_fake, target_labels)

        # Reconstruction: cycle-reconstructed images must match originals
        loss_rec = self.reconstruction(real_images, reconstructed_images)

        # Identity: optional regulariser
        loss_idt = torch.tensor(0.0, device=real_images.device)
        if identity_images is not None and self.lambda_idt > 0:
            loss_idt = self.identity(real_images, identity_images)

        # Total generator loss
        loss_total = (
            loss_adv_fake
            + self.lambda_cls * loss_cls_fake
            + self.lambda_rec * loss_rec
            + self.lambda_idt * loss_idt
        )

        return {
            "total": loss_total,
            "adv_fake": loss_adv_fake.item(),
            "cls_fake": loss_cls_fake.item(),
            "rec": loss_rec.item(),
            "idt": loss_idt.item(),
        }
