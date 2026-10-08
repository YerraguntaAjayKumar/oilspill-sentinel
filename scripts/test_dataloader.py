import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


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
# SETTINGS
# ============================================================

BATCH_SIZE = 4


# ============================================================
# CREATE DATASETS
# ============================================================

print("=" * 70)
print("PYTORCH DATALOADER TEST")
print("=" * 70)

print()
print("Creating datasets...")

train_dataset = OilSpillDataset(
    image_dir=train_image_dir,
    mask_dir=train_mask_dir,
    augment=True
)

val_dataset = OilSpillDataset(
    image_dir=val_image_dir,
    mask_dir=val_mask_dir,
    augment=False
)


# ============================================================
# CREATE DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# PRINT INFORMATION
# ============================================================

print()
print("=" * 70)
print("DATALOADER INFORMATION")
print("=" * 70)

print()
print("Batch size:", BATCH_SIZE)

print(
    "Training batches:",
    len(train_loader)
)

print(
    "Validation batches:",
    len(val_loader)
)


# ============================================================
# LOAD ONE TRAINING BATCH
# ============================================================

print()
print("=" * 70)
print("TRAINING BATCH")
print("=" * 70)

train_images, train_masks = next(
    iter(train_loader)
)

print()
print("Images type:", type(train_images))
print("Masks type:", type(train_masks))

print()
print("Images shape:", train_images.shape)
print("Masks shape:", train_masks.shape)

print()
print("Images dtype:", train_images.dtype)
print("Masks dtype:", train_masks.dtype)

print()
print(
    "Images minimum:",
    train_images.min().item()
)

print(
    "Images maximum:",
    train_images.max().item()
)

print(
    "Masks unique values:",
    torch.unique(train_masks)
)


# ============================================================
# LOAD ONE VALIDATION BATCH
# ============================================================

print()
print("=" * 70)
print("VALIDATION BATCH")
print("=" * 70)

val_images, val_masks = next(
    iter(val_loader)
)

print()
print("Images shape:", val_images.shape)
print("Masks shape:", val_masks.shape)

print()
print("Images dtype:", val_images.dtype)
print("Masks dtype:", val_masks.dtype)

print()
print(
    "Masks unique values:",
    torch.unique(val_masks)
)


# ============================================================
# CHECKS
# ============================================================

print()
print("=" * 70)
print("AUTOMATIC CHECKS")
print("=" * 70)

checks = {

    "Training batch has correct image shape":
        tuple(train_images.shape)
        == (BATCH_SIZE, 1, 512, 512),

    "Training batch has correct mask shape":
        tuple(train_masks.shape)
        == (BATCH_SIZE, 1, 512, 512),

    "Validation batch has correct image shape":
        tuple(val_images.shape)
        == (BATCH_SIZE, 1, 512, 512),

    "Validation batch has correct mask shape":
        tuple(val_masks.shape)
        == (BATCH_SIZE, 1, 512, 512),

    "Training images are float32":
        train_images.dtype
        == torch.float32,

    "Training masks are float32":
        train_masks.dtype
        == torch.float32,

    "Validation images are float32":
        val_images.dtype
        == torch.float32,

    "Validation masks are float32":
        val_masks.dtype
        == torch.float32,

    "Training masks are binary":
        torch.all(
            torch.isin(
                train_masks,
                torch.tensor([0.0, 1.0])
            )
        ).item(),

    "Validation masks are binary":
        torch.all(
            torch.isin(
                val_masks,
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
    print("ALL DATALOADER CHECKS PASSED")
    print("=" * 70)

else:

    print("=" * 70)
    print("SOME DATALOADER CHECKS FAILED")
    print("=" * 70)