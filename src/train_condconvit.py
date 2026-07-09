"""
CondConViT Training Script
==========================
Full training loop with validation, checkpointing, early stopping,
and comprehensive logging for the CondConViT classifier.

Usage::

    # Train on real data only (baseline)
    python -m src.train_condconvit --data_dir dataset/processed --epochs 50 --run_name condconvit_real

    # Train on augmented data (real + C3GAN synthetic)
    python -m src.train_condconvit --data_dir dataset/augmented --epochs 50 --run_name condconvit_augmented

Run ``python -m src.train_condconvit --help`` for all options.
"""

import os
import json
import time
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.condconvit import CondConViT
from src.preprocessing import get_dataloaders, CLASS_NAMES
from src.utils.metrics import compute_metrics
from src.utils.visualization import plot_training_curves, plot_confusion_matrix


# ======================================================================
# Training & Validation
# ======================================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch and return average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate and return average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate_on_test(model, loader, device, class_names):
    """Run full evaluation on test set."""
    model.eval()
    all_preds = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    return compute_metrics(all_labels, all_preds, class_names)


# ======================================================================
# Main
# ======================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # ------------------------------------------------------------------
    # Output directories
    # ------------------------------------------------------------------
    save_dir = os.path.join(args.save_dir, args.run_name)
    os.makedirs(save_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    # For augmented training, we use a special data directory layout:
    #   augmented/
    #   ├── train/     (augmented_train with real+synthetic)
    #   ├── val/       (real val only)
    #   └── test/      (real test only)
    #
    # The get_dataloaders function expects this structure.
    train_loader, val_loader, test_loader = get_dataloaders(
        args.data_dir, batch_size=args.batch_size
    )

    num_train = len(train_loader.dataset)
    num_val = len(val_loader.dataset)
    num_test = len(test_loader.dataset)
    print(f"[INFO] Train: {num_train} | Val: {num_val} | Test: {num_test}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = CondConViT(
        num_classes=args.num_classes,
        img_size=args.img_size,
        embed_dim=args.embed_dim,
        vit_depth=args.vit_depth,
        vit_heads=args.vit_heads,
        dropout=args.dropout,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] CondConViT parameters: {total_params:,} (trainable: {trainable_params:,})")

    # ------------------------------------------------------------------
    # Loss, Optimizer, Scheduler
    # ------------------------------------------------------------------
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
    }
    best_val_acc = 0.0
    patience_counter = 0

    print(f"\n{'='*60}")
    print(f" CondConViT Training -- {args.run_name}")
    print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        elapsed = time.time() - epoch_start
        lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch+1:3d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  |  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  |  "
            f"LR: {lr:.6f}  Time: {elapsed:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  -> New best val accuracy: {val_acc:.4f} (saved)")
        else:
            patience_counter += 1

        # Early stopping
        if args.patience > 0 and patience_counter >= args.patience:
            print(f"\n[INFO] Early stopping at epoch {epoch+1} "
                  f"(no improvement for {args.patience} epochs)")
            break

    # ------------------------------------------------------------------
    # Save training history
    # ------------------------------------------------------------------
    history_path = os.path.join(save_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    # ------------------------------------------------------------------
    # Plot training curves
    # ------------------------------------------------------------------
    curves_path = os.path.join(save_dir, "training_curves.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        plot_training_curves(history, save_path=curves_path)
        print(f"[PLOT] Training curves saved -> {curves_path}")
    except Exception as e:
        print(f"[WARN] Could not plot training curves: {e}")

    # ------------------------------------------------------------------
    # Final evaluation on test set
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f" Test Set Evaluation (best model)")
    print(f"{'='*60}\n")

    # Load best model
    model.load_state_dict(torch.load(
        os.path.join(save_dir, "best_model.pth"),
        map_location=device,
        weights_only=True,
    ))

    metrics = evaluate_on_test(model, test_loader, device, CLASS_NAMES)

    print(f"Test Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Test Precision: {metrics['precision']:.4f}")
    print(f"Test Recall:    {metrics['recall']:.4f}")
    print(f"Test F1-Score:  {metrics['f1']:.4f}")
    print(f"\nClassification Report:\n{metrics['report']}")

    # Save report
    report_path = os.path.join(save_dir, "test_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Run: {args.run_name}\n")
        f.write(f"Data: {args.data_dir}\n")
        f.write(f"Best Val Acc: {best_val_acc:.4f}\n")
        f.write(f"Test Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Test F1: {metrics['f1']:.4f}\n\n")
        f.write(metrics["report"])

    # Save confusion matrix
    cm_path = os.path.join(save_dir, "confusion_matrix.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        plot_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, save_path=cm_path)
        print(f"[PLOT] Confusion matrix saved -> {cm_path}")
    except Exception as e:
        print(f"[WARN] Could not plot confusion matrix: {e}")

    # Save metrics summary
    summary = {
        "run_name": args.run_name,
        "data_dir": args.data_dir,
        "best_val_acc": best_val_acc,
        "test_accuracy": metrics["accuracy"],
        "test_precision": metrics["precision"],
        "test_recall": metrics["recall"],
        "test_f1": metrics["f1"],
        "total_epochs": len(history["train_loss"]),
        "total_params": total_params,
    }
    summary_path = os.path.join(save_dir, "metrics_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f" Training complete! All results saved to: {save_dir}")
    print(f"{'='*60}")


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train CondConViT classifier")

    # Data
    parser.add_argument("--data_dir", type=str, default="dataset/processed",
                        help="Root data directory with train/val/test splits.")
    parser.add_argument("--num_classes", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=224)

    # Model
    parser.add_argument("--embed_dim", type=int, default=256,
                        help="ViT embedding dimension.")
    parser.add_argument("--vit_depth", type=int, default=4,
                        help="Number of ViT encoder layers.")
    parser.add_argument("--vit_heads", type=int, default=8,
                        help="Number of attention heads.")
    parser.add_argument("--dropout", type=float, default=0.3)

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stopping patience (0 to disable).")

    # Output
    parser.add_argument("--save_dir", type=str, default="models/condconvit",
                        help="Base directory for saving models and results.")
    parser.add_argument("--run_name", type=str, default="default",
                        help="Name for this training run (creates a subdirectory).")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
