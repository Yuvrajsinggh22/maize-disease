"""
C3GAN Training Script
=====================

Orchestrates the full training loop for the C3GAN Generator and
Discriminator on the maize disease dataset.

Usage::

    python -m src.c3gan.train_c3gan --epochs 200 --batch_size 16 --img_size 256

Run ``python -m src.c3gan.train_c3gan --help`` for all available options.
"""

import argparse
import json
import os
import sys
import time
import random

import torch
import torch.optim as optim
from torchvision.utils import save_image

from src.c3gan import Generator, Discriminator, get_train_loader, C3GANLoss


# ======================================================================
# Utility helpers
# ======================================================================

def denorm(tensor):
    """Convert images from [-1, 1] back to [0, 1] for saving."""
    return (tensor + 1.0) / 2.0


def generate_random_target_labels(real_labels, num_classes):
    """
    For each sample in *real_labels*, pick a uniformly random class that
    is **different** from the original class.  This ensures the generator
    always has to perform a non-trivial translation.

    Parameters
    ----------
    real_labels : Tensor  (N,) int64
    num_classes : int

    Returns
    -------
    target_labels : Tensor  (N,) int64
    target_onehot : Tensor  (N, num_classes) float32
    """
    batch_size = real_labels.size(0)
    target_labels = torch.zeros_like(real_labels)

    for i in range(batch_size):
        choices = list(range(num_classes))
        choices.remove(real_labels[i].item())
        target_labels[i] = random.choice(choices)

    target_onehot = torch.zeros(batch_size, num_classes, dtype=torch.float32)
    target_onehot.scatter_(1, target_labels.unsqueeze(1), 1.0)

    return target_labels, target_onehot


class LinearDecayLR:
    """
    Linearly decay the learning rate to zero over the last
    ``decay_epochs`` epochs.

    For example, with total_epochs=200 and decay_start_epoch=100 the LR
    stays constant for the first 100 epochs and then linearly decays to
    0 over epochs 100-200.
    """

    def __init__(self, optimizer, total_epochs, decay_start_epoch):
        self.optimizer = optimizer
        self.total_epochs = total_epochs
        self.decay_start_epoch = decay_start_epoch
        self.initial_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, current_epoch):
        if current_epoch < self.decay_start_epoch:
            return
        decay_ratio = 1.0 - (
            (current_epoch - self.decay_start_epoch)
            / (self.total_epochs - self.decay_start_epoch)
        )
        decay_ratio = max(decay_ratio, 0.0)
        for pg, init_lr in zip(self.optimizer.param_groups, self.initial_lrs):
            pg["lr"] = init_lr * decay_ratio


# ======================================================================
# Main training routine
# ======================================================================

def train(args):
    # ------------------------------------------------------------------
    # Device
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ------------------------------------------------------------------
    # Output directories
    # ------------------------------------------------------------------
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    train_loader, train_dataset = get_train_loader(
        root=args.train_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        drop_last=True,
    )
    num_classes = train_dataset.num_classes
    print(f"[INFO] Dataset loaded: {len(train_dataset)} samples, "
          f"{num_classes} classes")
    print(f"[INFO] Class distribution: {train_dataset.get_class_distribution()}")

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    G = Generator(
        img_channels=3,
        num_classes=num_classes,
        num_residual_blocks=args.num_residual_blocks,
        base_filters=args.g_base_filters,
    ).to(device)

    D = Discriminator(
        img_channels=3,
        num_classes=num_classes,
        base_filters=args.d_base_filters,
        n_layers=6,
    ).to(device)

    print(f"[INFO] Generator params:     {sum(p.numel() for p in G.parameters()):,}")
    print(f"[INFO] Discriminator params:  {sum(p.numel() for p in D.parameters()):,}")

    # ------------------------------------------------------------------
    # Optimizers
    # ------------------------------------------------------------------
    g_optimizer = optim.Adam(
        G.parameters(), lr=args.g_lr, betas=(0.5, 0.999)
    )
    d_optimizer = optim.Adam(
        D.parameters(), lr=args.d_lr, betas=(0.5, 0.999)
    )

    # ------------------------------------------------------------------
    # LR Schedulers -- linear decay in the second half of training
    # ------------------------------------------------------------------
    decay_start = args.epochs // 2
    g_scheduler = LinearDecayLR(g_optimizer, args.epochs, decay_start)
    d_scheduler = LinearDecayLR(d_optimizer, args.epochs, decay_start)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    criterion = C3GANLoss(
        lambda_cls=args.lambda_cls,
        lambda_rec=args.lambda_rec,
        lambda_idt=args.lambda_idt,
    )

    # ------------------------------------------------------------------
    # Resume from checkpoint (if exists)
    # ------------------------------------------------------------------
    start_epoch = 0
    history = []

    resume_path = os.path.join(args.model_dir, "checkpoint_latest.pth")
    if os.path.isfile(resume_path) and args.resume:
        print(f"[INFO] Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        g_optimizer.load_state_dict(ckpt["g_optimizer"])
        d_optimizer.load_state_dict(ckpt["d_optimizer"])
        start_epoch = ckpt["epoch"] + 1
        history = ckpt.get("history", [])
        print(f"[INFO] Resumed at epoch {start_epoch}")

    # ------------------------------------------------------------------
    # Fixed sample for visual progress tracking
    # ------------------------------------------------------------------
    fixed_images, fixed_labels, fixed_onehot = next(iter(train_loader))
    fixed_images = fixed_images[:min(8, args.batch_size)].to(device)
    fixed_labels = fixed_labels[:min(8, args.batch_size)]
    fixed_onehot = fixed_onehot[:min(8, args.batch_size)]

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f" C3GAN Training -- {args.epochs} epochs")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        G.train()
        D.train()

        epoch_d_losses = []
        epoch_g_losses = []

        for batch_idx, (real_images, real_labels_int, real_onehot) in enumerate(train_loader):
            real_images = real_images.to(device)
            real_labels_int = real_labels_int.to(device)
            real_onehot = real_onehot.to(device)

            # Generate random target labels (different from source)
            target_labels_int, target_onehot = generate_random_target_labels(
                real_labels_int.cpu(), num_classes
            )
            target_labels_int = target_labels_int.to(device)
            target_onehot = target_onehot.to(device)

            # ==============================================================
            # 1. Train Discriminator
            # ==============================================================
            # Generate fake images (detach from G graph)
            fake_images = G(real_images, target_onehot).detach()

            # Discriminator forward on real & fake
            out_src_real, out_cls_real = D(real_images)
            out_src_fake, _ = D(fake_images)

            d_loss_dict = criterion.discriminator_loss(
                out_src_real=out_src_real,
                out_src_fake=out_src_fake,
                out_cls_real=out_cls_real,
                real_labels=real_labels_int,
            )

            d_optimizer.zero_grad()
            d_loss_dict["total"].backward()
            d_optimizer.step()

            epoch_d_losses.append({k: v for k, v in d_loss_dict.items() if k != "total"})

            # ==============================================================
            # 2. Train Generator
            # ==============================================================
            # Forward: generate fake images (with G gradients this time)
            fake_images = G(real_images, target_onehot)

            # Discriminator judges the fakes
            out_src_fake, out_cls_fake = D(fake_images)

            # Cycle reconstruction: translate back to original domain
            reconstructed_images = G(fake_images, real_onehot)

            # Identity: translate with own label
            identity_images = None
            if args.lambda_idt > 0:
                identity_images = G(real_images, real_onehot)

            g_loss_dict = criterion.generator_loss(
                out_src_fake=out_src_fake,
                out_cls_fake=out_cls_fake,
                target_labels=target_labels_int,
                real_images=real_images,
                reconstructed_images=reconstructed_images,
                identity_images=identity_images,
            )

            g_optimizer.zero_grad()
            g_loss_dict["total"].backward()
            g_optimizer.step()

            epoch_g_losses.append({k: v for k, v in g_loss_dict.items() if k != "total"})

            # Print progress within epoch
            if (batch_idx + 1) % args.log_interval == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"  Epoch [{epoch+1}/{args.epochs}] "
                    f"Batch [{batch_idx+1}/{len(train_loader)}]  "
                    f"D_total: {d_loss_dict['total'].item():.4f}  "
                    f"G_total: {g_loss_dict['total'].item():.4f}  "
                    f"G_adv: {g_loss_dict['adv_fake']:.4f}  "
                    f"G_cls: {g_loss_dict['cls_fake']:.4f}  "
                    f"G_rec: {g_loss_dict['rec']:.4f}  "
                    f"G_idt: {g_loss_dict['idt']:.4f}"
                )

        # ------------------------------------------------------------------
        # Epoch summary
        # ------------------------------------------------------------------
        elapsed = time.time() - epoch_start

        # Average losses across the epoch
        avg_d = {k: sum(d[k] for d in epoch_d_losses) / len(epoch_d_losses)
                 for k in epoch_d_losses[0]}
        avg_g = {k: sum(d[k] for d in epoch_g_losses) / len(epoch_g_losses)
                 for k in epoch_g_losses[0]}

        epoch_record = {
            "epoch": epoch + 1,
            "d_losses": avg_d,
            "g_losses": avg_g,
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(epoch_record)

        print(
            f"Epoch [{epoch+1}/{args.epochs}] completed in {elapsed:.1f}s  |  "
            f"D_adv_real: {avg_d['adv_real']:.4f}  "
            f"D_adv_fake: {avg_d['adv_fake']:.4f}  "
            f"D_cls: {avg_d['cls_real']:.4f}  |  "
            f"G_adv: {avg_g['adv_fake']:.4f}  "
            f"G_cls: {avg_g['cls_fake']:.4f}  "
            f"G_rec: {avg_g['rec']:.4f}  "
            f"G_idt: {avg_g['idt']:.4f}"
        )

        # ------------------------------------------------------------------
        # LR decay
        # ------------------------------------------------------------------
        g_scheduler.step(epoch)
        d_scheduler.step(epoch)

        # ------------------------------------------------------------------
        # Save sample images
        # ------------------------------------------------------------------
        if (epoch + 1) % args.sample_interval == 0 or (epoch + 1) == args.epochs:
            G.eval()
            with torch.no_grad():
                # Translate fixed samples to every target class
                sample_list = [denorm(fixed_images)]
                for cls_idx in range(num_classes):
                    target_oh = torch.zeros(
                        fixed_images.size(0), num_classes, dtype=torch.float32, device=device
                    )
                    target_oh[:, cls_idx] = 1.0
                    translated = G(fixed_images, target_oh)
                    sample_list.append(denorm(translated))

                # Concatenate: rows = samples, columns = [original, cls0, cls1, ...]
                samples = torch.cat(sample_list, dim=3)  # concat along width
                sample_path = os.path.join(
                    args.sample_dir, f"epoch_{epoch+1:04d}.png"
                )
                save_image(samples, sample_path, nrow=1, padding=2)
                print(f"  [SAMPLE] Saved -> {sample_path}")
            G.train()

        # ------------------------------------------------------------------
        # Save checkpoints
        # ------------------------------------------------------------------
        checkpoint = {
            "epoch": epoch,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "g_optimizer": g_optimizer.state_dict(),
            "d_optimizer": d_optimizer.state_dict(),
            "history": history,
        }

        # Always save latest
        torch.save(checkpoint, os.path.join(args.model_dir, "checkpoint_latest.pth"))

        # Periodic full checkpoint
        if (epoch + 1) % args.checkpoint_interval == 0:
            ckpt_path = os.path.join(args.model_dir, f"checkpoint_epoch_{epoch+1:04d}.pth")
            torch.save(checkpoint, ckpt_path)
            print(f"  [CKPT] Saved -> {ckpt_path}")

    # ------------------------------------------------------------------
    # Save final models & history
    # ------------------------------------------------------------------
    torch.save(G.state_dict(), os.path.join(args.model_dir, "g_final.pth"))
    torch.save(D.state_dict(), os.path.join(args.model_dir, "d_final.pth"))

    history_path = os.path.join(args.result_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*60}")
    print(f" Training complete!  History saved to {history_path}")
    print(f"{'='*60}")


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the C3GAN model for maize disease image translation."
    )

    # Directories
    parser.add_argument("--train_dir", type=str,
                        default=os.path.join("dataset", "processed", "train"),
                        help="Path to the training split directory.")
    parser.add_argument("--model_dir", type=str,
                        default=os.path.join("models", "c3gan"),
                        help="Directory to save model checkpoints.")
    parser.add_argument("--sample_dir", type=str,
                        default=os.path.join("results", "c3gan", "samples"),
                        help="Directory for intermediate generated samples.")
    parser.add_argument("--result_dir", type=str,
                        default=os.path.join("results", "c3gan"),
                        help="Directory for training history and metrics.")

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=200,
                        help="Total number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Mini-batch size.")
    parser.add_argument("--img_size", type=int, default=256,
                        help="Target image spatial resolution.")
    parser.add_argument("--g_lr", type=float, default=1e-4,
                        help="Generator learning rate.")
    parser.add_argument("--d_lr", type=float, default=1e-4,
                        help="Discriminator learning rate.")

    # Loss weights
    parser.add_argument("--lambda_cls", type=float, default=1.0,
                        help="Weight for classification loss.")
    parser.add_argument("--lambda_rec", type=float, default=10.0,
                        help="Weight for reconstruction (cycle) loss.")
    parser.add_argument("--lambda_idt", type=float, default=5.0,
                        help="Weight for identity loss (0 to disable).")

    # Architecture
    parser.add_argument("--num_residual_blocks", type=int, default=6,
                        help="Number of residual blocks in the Generator.")
    parser.add_argument("--g_base_filters", type=int, default=64,
                        help="Base filter count for the Generator.")
    parser.add_argument("--d_base_filters", type=int, default=64,
                        help="Base filter count for the Discriminator.")

    # Misc
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader worker processes.")
    parser.add_argument("--log_interval", type=int, default=5,
                        help="Print loss every N batches.")
    parser.add_argument("--sample_interval", type=int, default=5,
                        help="Save sample images every N epochs.")
    parser.add_argument("--checkpoint_interval", type=int, default=25,
                        help="Save full checkpoint every N epochs.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from the latest checkpoint.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
