"""
C3GAN Synthetic Image Generator
================================

Loads a trained Generator checkpoint and translates source images into
every target disease class, saving the outputs under ``synthetic_data/``.

Usage::

    python -m src.c3gan.generate_c3gan --checkpoint models/c3gan/g_final.pth --source_dir dataset/processed/test
    python -m src.c3gan.generate_c3gan --checkpoint models/c3gan/g_final.pth --source_dir dataset/processed/train --num_images 50
"""

import argparse
import os

import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image

from src.c3gan import Generator


# ======================================================================
# Constants
# ======================================================================

CLASS_NAMES = ["common rust", "gray leaf spot", "healthy", "northern leaf blight"]
NUM_CLASSES = len(CLASS_NAMES)


# ======================================================================
# Helpers
# ======================================================================

def denorm(tensor):
    """Convert images from [-1, 1] back to [0, 1] for saving."""
    return (tensor + 1.0) / 2.0


def load_generator(checkpoint_path, device, num_residual_blocks=6, base_filters=64):
    """Load and return a Generator in eval mode."""
    G = Generator(
        img_channels=3,
        num_classes=NUM_CLASSES,
        num_residual_blocks=num_residual_blocks,
        base_filters=base_filters,
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    G.load_state_dict(state_dict)
    G.eval()
    print(f"[INFO] Generator loaded from {checkpoint_path}")
    return G


def get_transform(img_size):
    """Standard image transform matching the training pipeline."""
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def collect_images(source_dir, max_images=None):
    """
    Collect image paths from *source_dir*.  Supports both flat and
    class-subdirectory layouts.

    Returns a list of (path, source_class_name_or_None) tuples.
    """
    supported = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
    results = []

    # Check if source_dir has class subdirectories
    subdirs = [
        d for d in os.listdir(source_dir)
        if os.path.isdir(os.path.join(source_dir, d))
    ]

    if subdirs:
        for cls_name in sorted(subdirs):
            cls_dir = os.path.join(source_dir, cls_name)
            for fname in sorted(os.listdir(cls_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in supported:
                    results.append((os.path.join(cls_dir, fname), cls_name))
    else:
        for fname in sorted(os.listdir(source_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in supported:
                results.append((os.path.join(source_dir, fname), None))

    if max_images is not None and len(results) > max_images:
        results = results[:max_images]

    return results


# ======================================================================
# Generation
# ======================================================================

def generate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    G = load_generator(
        args.checkpoint, device,
        num_residual_blocks=args.num_residual_blocks,
        base_filters=args.g_base_filters,
    )
    transform = get_transform(args.img_size)

    # Create output directories
    for cls_name in CLASS_NAMES:
        os.makedirs(os.path.join(args.output_dir, cls_name), exist_ok=True)

    image_paths = collect_images(args.source_dir, max_images=args.num_images)
    print(f"[INFO] Found {len(image_paths)} source images")

    total_generated = 0

    with torch.no_grad():
        for img_idx, (img_path, src_class) in enumerate(image_paths):
            # Load and transform image
            image = Image.open(img_path).convert("RGB")
            image_tensor = transform(image).unsqueeze(0).to(device)  # (1, 3, H, W)

            basename = os.path.splitext(os.path.basename(img_path))[0]
            src_tag = src_class.replace(" ", "_") if src_class else "unknown"

            # Translate to every target class
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                # Skip translating to the same class (optional)
                if src_class and cls_name == src_class and args.skip_same_class:
                    continue

                # Build one-hot target
                target_onehot = torch.zeros(1, NUM_CLASSES, dtype=torch.float32, device=device)
                target_onehot[0, cls_idx] = 1.0

                # Generate
                fake = G(image_tensor, target_onehot)
                fake = denorm(fake.squeeze(0).cpu())

                # Save
                out_name = f"{basename}_from_{src_tag}.png"
                out_path = os.path.join(args.output_dir, cls_name, out_name)
                save_image(fake, out_path)
                total_generated += 1

            if (img_idx + 1) % 10 == 0 or (img_idx + 1) == len(image_paths):
                print(f"  Processed {img_idx + 1}/{len(image_paths)} images "
                      f"({total_generated} synthetic images generated)")

    print(f"\n[DONE] Generated {total_generated} synthetic images -> {args.output_dir}")


# ======================================================================
# CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic maize disease images using a trained C3GAN Generator."
    )

    parser.add_argument("--checkpoint", type=str,
                        default=os.path.join("models", "c3gan", "g_final.pth"),
                        help="Path to the trained Generator weights (.pth).")
    parser.add_argument("--source_dir", type=str,
                        default=os.path.join("dataset", "processed", "test"),
                        help="Directory of source images to translate.")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join("synthetic_data", "c3gan_generated"),
                        help="Output directory for generated images.")
    parser.add_argument("--img_size", type=int, default=256,
                        help="Image resolution (must match training).")
    parser.add_argument("--num_images", type=int, default=None,
                        help="Max number of source images to process (None = all).")
    parser.add_argument("--skip_same_class", action="store_true",
                        help="Skip generating images for the same class as source.")
    parser.add_argument("--num_residual_blocks", type=int, default=6,
                        help="Must match the Generator architecture used during training.")
    parser.add_argument("--g_base_filters", type=int, default=64,
                        help="Must match the Generator base_filters used during training.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(args)
