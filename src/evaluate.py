"""
Evaluate the trained model on the held-out test set (data/test/).

Usage:
    python src/evaluate.py
    python src/evaluate.py --checkpoint outputs/checkpoints/best_model.pth

Outputs:
    outputs/confusion_matrix.png
    outputs/classification_report.txt
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import build_test_loader, CLASS_LABELS, CLASS_NAMES
from src.model import build_model, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate lung cancer classifier on test set")
    p.add_argument("--checkpoint",  default="outputs/checkpoints/best_model.pth", type=str)
    p.add_argument("--data_dir",    default="data",    type=str)
    p.add_argument("--batch_size",  default=32,        type=int)
    p.add_argument("--num_workers", default=0,         type=int)
    p.add_argument("--output_dir",  default="outputs", type=str)
    return p.parse_args()


def collect_predictions(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluating test set"):
            outputs = model(images.to(device))
            probs   = torch.softmax(outputs, dim=1)
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    cm     = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    labels = [CLASS_LABELS.get(c, c) for c in class_names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=axes[0], linewidths=0.5)
    axes[0].set_title("Confusion Matrix (counts)")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=axes[1],
                linewidths=0.5, vmin=0, vmax=100)
    axes[1].set_title("Confusion Matrix (% per true class)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")

    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"Confusion matrix -> {path}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")

    test_loader, class_names = build_test_loader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_model(num_classes=len(class_names)).to(device)
    epoch, saved_metrics = load_checkpoint(model, args.checkpoint, device=device)
    print(f"Loaded checkpoint — epoch {epoch} | saved val acc: {saved_metrics.get('val_acc', 'N/A')}")

    y_true, y_pred, _ = collect_predictions(model, test_loader, device)

    accuracy = (y_true == y_pred).mean()
    print(f"\nTest accuracy: {accuracy:.4f}  ({accuracy*100:.2f}%)")

    labels = [CLASS_LABELS.get(c, c) for c in class_names]
    report = classification_report(y_true, y_pred, target_names=labels, digits=4)
    print("\nClassification Report:\n")
    print(report)

    report_path = os.path.join(args.output_dir, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test accuracy: {accuracy:.4f}\n\n{report}")
    print(f"Report -> {report_path}")

    plot_confusion_matrix(y_true, y_pred, class_names, args.output_dir)

    cm = confusion_matrix(y_true, y_pred)
    print("\nPer-class accuracy:")
    for i, name in enumerate(labels):
        acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"  {name:40s}: {acc:.4f}  ({acc*100:.2f}%)")


if __name__ == "__main__":
    main()
