"""
Training script for the lung cancer classification model.

Usage:
    python src/train.py
    python src/train.py --epochs 20 --batch_size 16 --lr 1e-4

Reads from:  data/train/
Outputs to:  outputs/checkpoints/best_model.pth
             outputs/checkpoints/last_model.pth
             outputs/training_curves.png
"""

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import build_train_val_loaders
from src.model import build_model, count_trainable_params, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="Train lung cancer classifier")
    p.add_argument("--data_dir",     default="data",    type=str)
    p.add_argument("--epochs",       default=20,        type=int)
    p.add_argument("--batch_size",   default=32,        type=int)
    p.add_argument("--lr",           default=1e-4,      type=float)
    p.add_argument("--weight_decay", default=1e-4,      type=float)
    p.add_argument("--num_workers",  default=0,         type=int,
                   help="0 is safest on Windows; increase if you have many CPU cores")
    p.add_argument("--output_dir",   default="outputs", type=str)
    p.add_argument("--seed",         default=42,        type=int)
    p.add_argument("--no_unfreeze",  action="store_true",
                   help="Only train the classifier head, keep layer4 frozen")
    return p.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train() if training else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in tqdm(loader, desc="train" if training else "val  ", leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += images.size(0)

    return total_loss / total, correct / total


def plot_curves(history, output_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"],   label="Val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150); plt.close()
    print(f"Training curves -> {path}")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )
    print(f"Device: {device}")
    if device.type == "cpu":
        print("WARNING: Training on CPU will be slow. GPU (CUDA) is strongly recommended.")

    train_loader, val_loader, class_names = build_train_val_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = build_model(num_classes=len(class_names), unfreeze_layer4=not args.no_unfreeze).to(device)
    info = count_trainable_params(model)
    print(f"Params — total: {info['total']:,} | trainable: {info['trainable']:,} | frozen: {info['frozen']:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"\nTraining for {args.epochs} epochs...\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, optimizer, device, training=False)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        marker = " *" if val_acc > best_val_acc else ""
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
            f"{time.time()-t0:.0f}s{marker}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, epoch,
                {"val_acc": val_acc, "val_loss": val_loss, "class_names": class_names},
                os.path.join(args.output_dir, "checkpoints", "best_model.pth"),
            )

    save_checkpoint(
        model, optimizer, args.epochs,
        {"val_acc": val_acc, "val_loss": val_loss, "class_names": class_names},
        os.path.join(args.output_dir, "checkpoints", "last_model.pth"),
    )
    print(f"\nBest val accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    plot_curves(history, args.output_dir)


if __name__ == "__main__":
    main()
