"""
Lung cancer histopathology dataset loader.

Expected data directory layout (after running split_data.py):
    data/
    ├── train/
    │   ├── lung_aca/   (lung adenocarcinoma — training images)
    │   ├── lung_n/     (normal / benign — training images)
    │   └── lung_scc/   (squamous cell carcinoma — training images)
    └── test/
        ├── lung_aca/
        ├── lung_n/
        └── lung_scc/

Source: LC25000 dataset
"""

import os
from pathlib import Path

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


CLASS_NAMES = ["lung_aca", "lung_n", "lung_scc"]
CLASS_LABELS = {
    "lung_aca": "Lung Adenocarcinoma",
    "lung_n":   "Lung Normal",
    "lung_scc": "Lung Squamous Cell Carcinoma",
}

# ImageNet normalisation stats — required for ResNet pretrained weights
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

TRAIN_TRANSFORMS = transforms.Compose([
    transforms.Resize((144, 144)),
    transforms.RandomCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

EVAL_TRANSFORMS = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


def _verify_split(data_dir: str, split: str) -> Path:
    path = Path(data_dir) / split
    if not path.exists():
        raise FileNotFoundError(
            f"Expected '{path}' but it doesn't exist.\n"
            "Run split_data.py first to create the train/test folders."
        )
    missing = [c for c in CLASS_NAMES if not (path / c).exists()]
    if missing:
        raise FileNotFoundError(f"Missing class folders inside '{path}': {missing}")
    return path


def build_train_val_loaders(
    data_dir: str = "data",
    batch_size: int = 32,
    val_split: float = 0.15,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Returns (train_loader, val_loader, class_names).

    Reads from data/train/ and carves out a stratified val split in memory
    (no files are moved — val images come from the train folder).
    """
    train_dir = _verify_split(data_dir, "train")

    full = datasets.ImageFolder(str(train_dir), transform=TRAIN_TRANSFORMS)
    eval_full = datasets.ImageFolder(str(train_dir), transform=EVAL_TRANSFORMS)

    targets = [label for _, label in full.samples]
    all_idx = list(range(len(full)))

    train_idx, val_idx = train_test_split(
        all_idx, test_size=val_split, stratify=targets, random_state=seed
    )

    train_set = Subset(full,      train_idx)
    val_set   = Subset(eval_full, val_idx)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"Train: {len(train_set)} images | Val: {len(val_set)} images")
    print(f"Classes: {full.classes}")
    return train_loader, val_loader, full.classes


def build_test_loader(
    data_dir: str = "data",
    batch_size: int = 32,
    num_workers: int = 4,
):
    """Returns (test_loader, class_names) — reads from data/test/."""
    test_dir = _verify_split(data_dir, "test")
    test_set = datasets.ImageFolder(str(test_dir), transform=EVAL_TRANSFORMS)
    loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    print(f"Test:  {len(test_set)} images | Classes: {test_set.classes}")
    return loader, test_set.classes
