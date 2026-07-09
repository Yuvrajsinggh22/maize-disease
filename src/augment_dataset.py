"""
Dataset Augmentation Script
============================
Combines real training images with C3GAN-generated synthetic images
to create an augmented training dataset.

Usage::

    python -m src.augment_dataset
"""

import os
import shutil
from pathlib import Path


# Mapping between synthetic folder names (underscored) and real folder names (spaces)
CLASS_MAP = {
    "common_rust": "common rust",
    "gray_leaf_spot": "gray leaf spot",
    "healthy": "healthy",
    "northern_leaf_blight": "northern leaf blight",
}


def augment_dataset(
    real_train_dir: str = os.path.join("dataset", "processed", "train"),
    synthetic_dir: str = os.path.join("synthetic_data", "c3gan_generated"),
    output_dir: str = os.path.join("dataset", "augmented_train"),
):
    """
    Merge real training images with C3GAN synthetic images into
    a single augmented training directory.

    The output directory structure mirrors the real training directory:
        augmented_train/
        ├── common rust/
        ├── gray leaf spot/
        ├── healthy/
        └── northern leaf blight/
    """
    supported = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

    print("=" * 60)
    print(" Dataset Augmentation")
    print("=" * 60)

    total_real = 0
    total_synthetic = 0

    for synthetic_name, real_name in CLASS_MAP.items():
        # Paths
        real_class_dir = os.path.join(real_train_dir, real_name)
        synthetic_class_dir = os.path.join(synthetic_dir, synthetic_name)
        output_class_dir = os.path.join(output_dir, real_name)

        os.makedirs(output_class_dir, exist_ok=True)

        # Copy real images
        real_count = 0
        if os.path.isdir(real_class_dir):
            for fname in os.listdir(real_class_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext in supported:
                    src = os.path.join(real_class_dir, fname)
                    dst = os.path.join(output_class_dir, fname)
                    shutil.copy2(src, dst)
                    real_count += 1

        # Copy synthetic images (prefix with 'syn_' to avoid name collisions)
        syn_count = 0
        if os.path.isdir(synthetic_class_dir):
            for fname in os.listdir(synthetic_class_dir):
                ext = os.path.splitext(fname)[1].lower()
                if ext in supported:
                    src = os.path.join(synthetic_class_dir, fname)
                    dst = os.path.join(output_class_dir, f"syn_{fname}")
                    shutil.copy2(src, dst)
                    syn_count += 1

        total_real += real_count
        total_synthetic += syn_count
        print(f"  {real_name:25s}  real: {real_count:4d}  synthetic: {syn_count:4d}  total: {real_count + syn_count:4d}")

    print(f"\n  Total real:      {total_real}")
    print(f"  Total synthetic: {total_synthetic}")
    print(f"  Total combined:  {total_real + total_synthetic}")
    print(f"\n  Augmented dataset saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    augment_dataset()
