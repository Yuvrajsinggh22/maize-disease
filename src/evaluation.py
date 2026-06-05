"""
Model Evaluation Module
=======================
Evaluate trained models on the test set and generate reports.
"""

import os
import torch
import numpy as np
from src.preprocessing import get_dataloaders, CLASS_NAMES
from src.utils.metrics import compute_metrics
from src.utils.visualization import plot_confusion_matrix


def evaluate_model(model, test_loader, device, model_name: str,
                   save_dir: str = "results"):
    """Run evaluation on test set and save results."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds, CLASS_NAMES)

    # Save classification report
    report_path = os.path.join(save_dir, "classification_reports", f"{model_name}.txt")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        f.write(metrics["report"])

    # Save confusion matrix
    cm_path = os.path.join(save_dir, "confusion_matrices", f"{model_name}_cm.png")
    os.makedirs(os.path.dirname(cm_path), exist_ok=True)
    plot_confusion_matrix(metrics["confusion_matrix"], CLASS_NAMES, cm_path)

    print(f"[{model_name}] Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")
    return metrics
