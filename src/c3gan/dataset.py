"""
C3GAN Dataset Loader
====================

Provides a PyTorch ``Dataset`` and a convenience ``DataLoader`` factory for
loading maize disease images for C3GAN training.

Each sample returned is a tuple::

    (image_tensor, class_index, one_hot_label)

* ``image_tensor`` – Float tensor of shape ``(3, H, W)`` normalised to
  ``[-1, 1]`` (matching the Generator's Tanh output range).
* ``class_index``  – Integer class label (``0 .. num_classes-1``).
* ``one_hot_label`` – Float tensor of shape ``(num_classes,)`` suitable
  for direct concatenation with the image inside the Generator.
"""

import os
from typing import Tuple, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class MaizeDiseaseDataset(Dataset):
    """
    PyTorch Dataset for the maize disease training images.

    The dataset root is expected to have the following layout::

        root/
        ├── common rust/
        ├── gray leaf spot/
        ├── healthy/
        └── northern leaf blight/

    Class names are auto-detected by scanning subdirectories and then
    sorted alphabetically so that label assignments are deterministic
    across runs and machines.

    Parameters
    ----------
    root : str
        Path to the dataset split directory (e.g. ``dataset/train``).
    img_size : int, default=256
        Target spatial size.  All images are resized to
        ``(img_size, img_size)`` regardless of their original aspect
        ratio.  This is required because the Generator and
        Discriminator expect a fixed spatial resolution.
    num_classes : int or None, default=None
        Total number of disease classes.  If ``None``, it is
        automatically inferred from the number of subdirectories
        found under ``root``.
    """

    # Supported image file extensions
    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        root: str,
        img_size: int = 256,
        num_classes: Optional[int] = None,
    ):
        super().__init__()
        self.root = root
        self.img_size = img_size

        # ------------------------------------------------------------------
        # 1. Auto-detect class names from subdirectories
        # ------------------------------------------------------------------
        # Sorting guarantees that the mapping class_name → index is
        # reproducible regardless of filesystem ordering.
        self.class_names: List[str] = sorted(
            [
                d
                for d in os.listdir(root)
                if os.path.isdir(os.path.join(root, d))
            ]
        )

        if len(self.class_names) == 0:
            raise FileNotFoundError(
                f"No class subdirectories found under '{root}'."
            )

        self.num_classes: int = (
            num_classes if num_classes is not None else len(self.class_names)
        )

        # Mapping: class name → integer index
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}

        # ------------------------------------------------------------------
        # 2. Collect all image paths and their corresponding labels
        # ------------------------------------------------------------------
        self.samples: List[Tuple[str, int]] = []

        for class_name, class_idx in self.class_to_idx.items():
            class_dir = os.path.join(root, class_name)
            for fname in sorted(os.listdir(class_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in self.SUPPORTED_EXTENSIONS:
                    self.samples.append(
                        (os.path.join(class_dir, fname), class_idx)
                    )

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"No supported image files found under '{root}'."
            )

        # ------------------------------------------------------------------
        # 3. Define the image transform pipeline
        # ------------------------------------------------------------------
        # Resize → Tensor → Normalise to [-1, 1]
        #
        # transforms.ToTensor() converts a PIL Image (0–255 uint8) to a
        # float tensor in [0, 1].  The subsequent Normalize with
        # mean=0.5 and std=0.5 maps [0, 1] → [-1, 1]:
        #
        #     output = (input - 0.5) / 0.5
        #     input=0  → output=-1
        #     input=1  → output=+1
        #
        # This range matches the Tanh activation of the Generator's
        # output layer, which is critical for stable GAN training.
        self.transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                ),
            ]
        )

    # ------------------------------------------------------------------
    # Dataset Protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor]:
        """
        Returns
        -------
        image : torch.Tensor
            Shape ``(3, img_size, img_size)``, values in ``[-1, 1]``.
        class_idx : int
            Integer class label.
        one_hot : torch.Tensor
            One-hot encoded label of shape ``(num_classes,)``.
        """
        img_path, class_idx = self.samples[idx]

        # Load image and ensure RGB mode
        image = Image.open(img_path).convert("RGB")

        # Apply resize + normalisation pipeline
        image = self.transform(image)

        # Build one-hot label vector
        one_hot = torch.zeros(self.num_classes, dtype=torch.float32)
        one_hot[class_idx] = 1.0

        return image, class_idx, one_hot

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def get_class_distribution(self) -> dict:
        """Return a dict mapping class names to their sample counts."""
        counts = {name: 0 for name in self.class_names}
        for _, class_idx in self.samples:
            counts[self.class_names[class_idx]] += 1
        return counts

    def __repr__(self) -> str:
        dist = self.get_class_distribution()
        lines = [
            f"MaizeDiseaseDataset(root='{self.root}', "
            f"img_size={self.img_size}, "
            f"num_classes={self.num_classes}, "
            f"total_samples={len(self)})",
        ]
        for name, count in dist.items():
            lines.append(f"  {name}: {count}")
        return "\n".join(lines)


# ======================================================================
# DataLoader Factory
# ======================================================================

def get_train_loader(
    root: str,
    img_size: int = 256,
    batch_size: int = 16,
    num_workers: int = 2,
    shuffle: bool = True,
    drop_last: bool = True,
    num_classes: Optional[int] = None,
) -> Tuple[DataLoader, MaizeDiseaseDataset]:
    """
    Convenience factory that creates a ``MaizeDiseaseDataset`` and wraps
    it in a ``DataLoader`` ready for C3GAN training.

    Parameters
    ----------
    root : str
        Path to the training split (e.g. ``dataset/train``).
    img_size : int
        Target image size.
    batch_size : int
        Mini-batch size.
    num_workers : int
        Number of parallel data-loading workers.
    shuffle : bool
        Whether to shuffle the dataset every epoch.
    drop_last : bool
        Whether to drop the last incomplete batch.  Recommended for
        GAN training to avoid batch-size mismatches in BatchNorm /
        InstanceNorm layers.
    num_classes : int or None
        Passed through to ``MaizeDiseaseDataset``.

    Returns
    -------
    loader : DataLoader
        Ready-to-iterate DataLoader.
    dataset : MaizeDiseaseDataset
        The underlying dataset object (useful for inspecting class
        names, distributions, etc.).
    """
    dataset = MaizeDiseaseDataset(
        root=root,
        img_size=img_size,
        num_classes=num_classes,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )

    return loader, dataset
