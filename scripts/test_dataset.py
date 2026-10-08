import sys
from pathlib import Path

import numpy as np
import torch


# ============================================================
# MAKE src/ AVAILABLE
# ============================================================

project_root = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(project_root)
)


# ============================================================
# IMPORT DATASET
# ============================================================

from src.dataset import OilSpillDataset


# ============================================================
# PATHS
# ============================================================

train_image_dir = (
    project_root /
    "data/processed/patches/train/images"
)

train_mask_dir = (
    project_root /
    "data/processed/patches/train/masks"
)

val_image_dir = (
    project_root /
    "data/processed/patches/val/images"
)

val_mask_dir = (
    project_root /
    "data/processed/patches/val/masks"
)


# ============================================================
# CREATE DATASETS
# ============================================================

print("=" * 70)
print("PYTORCH DATASET TEST")
print("=" * 70)

print()
print("Creating training dataset...")

train_dataset = OilSpillDataset(
    image_dir=train_image_dir,
    mask_dir=train_mask_dir,
    augment=True
)

print()
print("Creating validation dataset...")

val_dataset = OilSpillDataset(
    image_dir=val_image_dir,
    mask_dir=val_mask_dir,
    augment=False
)


# ============================================================
# DATASET LENGTH
# ============================================================

print()
print("=" * 70)
print("DATASET SIZES")
print("=" * 70)

print()
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# ============================================================
# LOAD ONE TRAINING SAMPLE
# ============================================================

print()
print("=" * 70)
print("TRAINING SAMPLE TEST")
print("=" * 70)

train_image, train_mask = train_dataset[0]

print()
print("Image type:", type(train_image))
print("Mask type:", type(train_mask))

print()
print("Image shape:", train_image.shape)
print("Mask shape:", train_mask.shape)

print()
print("Image dtype:", train_image.dtype)
print("Mask dtype:", train_mask.dtype)

print()
print(
    "Image minimum:",
    torch.min(train_image).item()
)

print(
    "Image maximum:",
    torch.max(train_image).item()
)

print(
    "Image mean:",
    torch.mean(train_image).item()
)

print(
    "Image standard deviation:",
    torch.std(train_image).item()
)

print()
print(
    "Mask unique values:",
    torch.unique(train_mask)
)


# ============================================================
# LOAD ONE VALIDATION SAMPLE
# ============================================================

print()
print("=" * 70)
print("VALIDATION SAMPLE TEST")
print("=" * 70)

val_image, val_mask = val_dataset[0]

print()
print("Image type:", type(val_image))
print("Mask type:", type(val_mask))

print()
print("Image shape:", val_image.shape)
print("Mask shape:", val_mask.shape)

print()
print("Image dtype:", val_image.dtype)
print("Mask dtype:", val_mask.dtype)

print()
print(
    "Image minimum:",
    torch.min(val_image).item()
)

print(
    "Image maximum:",
    torch.max(val_image).item()
)

print(
    "Image mean:",
    torch.mean(val_image).item()
)

print(
    "Image standard deviation:",
    torch.std(val_image).item()
)

print()
print(
    "Mask unique values:",
    torch.unique(val_mask)
)


# ============================================================
# VALIDATION CHECKS
# ============================================================

print()
print("=" * 70)
print("AUTOMATIC CHECKS")
print("=" * 70)

checks = {
    "Training dataset has 350 samples":
        len(train_dataset) == 350,

    "Validation dataset has 120 samples":
        len(val_dataset) == 120,

    "Training image shape is [1, 512, 512]":
        tuple(train_image.shape) == (1, 512, 512),

    "Training mask shape is [1, 512, 512]":
        tuple(train_mask.shape) == (1, 512, 512),

    "Validation image shape is [1, 512, 512]":
        tuple(val_image.shape) == (1, 512, 512),

    "Validation mask shape is [1, 512, 512]":
        tuple(val_mask.shape) == (1, 512, 512),

    "Training image dtype is float32":
        train_image.dtype == torch.float32,

    "Training mask dtype is float32":
        train_mask.dtype == torch.float32,

    "Validation image dtype is float32":
        val_image.dtype == torch.float32,

    "Validation mask dtype is float32":
        val_mask.dtype == torch.float32,

    "Training mask is binary":
        torch.all(
            torch.isin(
                train_mask,
                torch.tensor([0.0, 1.0])
            )
        ).item(),

    "Validation mask is binary":
        torch.all(
            torch.isin(
                val_mask,
                torch.tensor([0.0, 1.0])
            )
        ).item(),
}


all_passed = True

print()

for name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}"
    )

    if not passed:
        all_passed = False


print()

if all_passed:

    print("=" * 70)
    print("ALL DATASET CHECKS PASSED")
    print("=" * 70)

else:

    print("=" * 70)
    print("SOME DATASET CHECKS FAILED")
    print("=" * 70)