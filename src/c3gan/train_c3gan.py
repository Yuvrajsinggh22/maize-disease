"""
C3GAN Training Script
=====================
Adversarial training loop for the C3GAN model.
"""

import os
import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from src.c3gan.generator import Generator
from src.c3gan.discriminator import Discriminator


def parse_args():
    parser = argparse.ArgumentParser(description="Train C3GAN")
    parser.add_argument("--data_dir", type=str, default="dataset/processed/train")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--save_dir", type=str, default="models/c3gan")
    return parser.parse_args()


def train():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TODO: implement GAN training loop
    print(f"Training C3GAN on {device}")


if __name__ == "__main__":
    train()
