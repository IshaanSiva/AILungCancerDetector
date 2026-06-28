"""
Splits lung_image_sets into data/train and data/test folders.

Run once:
    python split_data.py

Result:
    data/train/lung_aca/    (~4000 images)
    data/train/lung_n/      (~4000 images)
    data/train/lung_scc/    (~4000 images)
    data/test/lung_aca/     (~1000 images)
    data/test/lung_n/       (~1000 images)
    data/test/lung_scc/     (~1000 images)
"""

import os
import random
import shutil
from pathlib import Path

SEED       = 42
TEST_RATIO = 0.20
SRC_DIR    = Path("data/lung_image_sets")
TRAIN_DIR  = Path("data/train")
TEST_DIR   = Path("data/test")
CLASSES    = ["lung_aca", "lung_n", "lung_scc"]

random.seed(SEED)


def split():
    if TRAIN_DIR.exists():
        print("data/train already exists — delete it first if you want to re-split.")
        return

    TRAIN_DIR.mkdir(parents=True)
    TEST_DIR.mkdir(parents=True)

    for cls in CLASSES:
        src = SRC_DIR / cls
        images = sorted(src.glob("*"))
        images = [f for f in images if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}]
        random.shuffle(images)

        n_test  = int(len(images) * TEST_RATIO)
        test_files  = images[:n_test]
        train_files = images[n_test:]

        (TRAIN_DIR / cls).mkdir()
        (TEST_DIR  / cls).mkdir()

        for f in train_files:
            shutil.copy2(f, TRAIN_DIR / cls / f.name)
        for f in test_files:
            shutil.copy2(f, TEST_DIR  / cls / f.name)

        print(f"{cls}: {len(train_files)} train | {len(test_files)} test")

    print("\nDone. Folders created:")
    print(f"  {TRAIN_DIR}")
    print(f"  {TEST_DIR}")


if __name__ == "__main__":
    split()
