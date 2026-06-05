"""
Data Preprocessing Module
=========================
Handles image preprocessing, augmentation, and train/val/test splitting
for the maize disease dataset.
"""

import os
import shutil
from pathlib import Path

import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

# ── Configuration ──────────────────────────────────────────
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
CLASS_NAMES = ["common_rust", "gray_leaf_spot", "healthy", "northern_leaf_blight"]

# ── Transforms ─────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_test_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def get_dataloaders(data_dir: str, batch_size: int = BATCH_SIZE):
    """Create train, validation, and test DataLoaders."""
    train_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "train"), transform=train_transforms
    )
    val_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "val"), transform=val_test_transforms
    )
    test_dataset = datasets.ImageFolder(
        os.path.join(data_dir, "test"), transform=val_test_transforms
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    data_dir = "dataset/processed"
    train_loader, val_loader, test_loader = get_dataloaders(data_dir)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")
