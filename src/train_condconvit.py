"""
CondConViT Training Script
==========================
Training loop, validation, checkpointing, and logging
for the CondConViT model.
"""

import os
import json
import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from src.condconvit import CondConViT
from src.preprocessing import get_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="Train CondConViT")
    parser.add_argument("--data_dir", type=str, default="dataset/processed")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--save_dir", type=str, default="models/condconvit")
    return parser.parse_args()


def train():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TODO: implement training loop
    print(f"Training on {device}")


if __name__ == "__main__":
    train()
