"""
ResNet18 transfer learning model for lung cancer classification.

ResNet18 is used for CPU training — it's ~4x faster than ResNet50 while
still achieving 95%+ accuracy on LC25000 with transfer learning. Swap to
ResNet50 if a GPU is available (change one line in build_model).

Strategy:
  1. Load ResNet18 pretrained on ImageNet.
  2. Freeze all convolutional layers initially (feature extractor phase).
  3. Replace the final FC layer with a new head for num_classes outputs.
  4. Optionally unfreeze the last residual block (layer4) for fine-tuning.
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int = 3, unfreeze_layer4: bool = True) -> nn.Module:
    """
    Returns a ResNet18 model adapted for lung cancer classification.

    Args:
        num_classes:      Number of output classes (default 3: aca, n, scc).
        unfreeze_layer4:  If True, layer4 (last residual block) is trainable
                          along with the classification head. All earlier layers
                          stay frozen. Set False to only train the head.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Optionally unfreeze layer4 for domain adaptation
    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Replace classifier head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.4),
        nn.Linear(512, num_classes),
    )

    return model


def count_trainable_params(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def save_checkpoint(model: nn.Module, optimizer, epoch: int, metrics: dict, path: str):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(model: nn.Module, path: str, optimizer=None, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("epoch", 0), checkpoint.get("metrics", {})
