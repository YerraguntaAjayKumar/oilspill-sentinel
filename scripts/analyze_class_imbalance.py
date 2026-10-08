import sys
from pathlib import Path

import numpy as np
import rasterio


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# DATA PATH
# ============================================================

TRAIN_MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "train"
    / "masks"
)


# ============================================================
# START
# ============================================================

print("=" * 70)
print("TRAINING DATA CLASS IMBALANCE ANALYSIS")
print("=" * 70)

print()
print(f"Mask directory:")
print(TRAIN_MASK_DIR)


# ============================================================
# FIND MASKS
# ============================================================

mask_files = sorted(
    TRAIN_MASK_DIR.glob("*.tif")
)

print()
print(f"Training mask files: {len(mask_files)}")


# ============================================================
# COUNT PIXELS
# ============================================================

total_pixels = 0
oil_pixels = 0
background_pixels = 0

oil_patch_count = 0
background_only_patch_count = 0


for index, mask_path in enumerate(mask_files):

    with rasterio.open(mask_path) as src:

        mask = src.read(1)

    # Convert to binary
    mask = mask > 0

    total = mask.size
    oil = np.count_nonzero(mask)
    background = total - oil

    total_pixels += total
    oil_pixels += oil
    background_pixels += background

    if oil > 0:
        oil_patch_count += 1
    else:
        background_only_patch_count += 1


# ============================================================
# CALCULATE RATIOS
# ============================================================

oil_percentage = (
    oil_pixels / total_pixels
) * 100

background_percentage = (
    background_pixels / total_pixels
) * 100

background_to_oil_ratio = (
    background_pixels / oil_pixels
)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("PIXEL COUNTS")
print("=" * 70)

print()
print(
    f"Total pixels:       {total_pixels:,}"
)

print(
    f"Oil pixels:         {oil_pixels:,}"
)

print(
    f"Background pixels:  {background_pixels:,}"
)


print()
print("=" * 70)
print("PERCENTAGES")
print("=" * 70)

print()
print(
    f"Oil:                {oil_percentage:.4f}%"
)

print(
    f"Background:         {background_percentage:.4f}%"
)


print()
print("=" * 70)
print("CLASS RATIO")
print("=" * 70)

print()
print(
    f"Background : Oil = "
    f"{background_to_oil_ratio:.2f} : 1"
)


print()
print("=" * 70)
print("PATCH DISTRIBUTION")
print("=" * 70)

print()
print(
    f"Total patches:              {len(mask_files)}"
)

print(
    f"Oil-containing patches:     {oil_patch_count}"
)

print(
    f"Background-only patches:    "
    f"{background_only_patch_count}"
)


# ============================================================
# POS_WEIGHT
# ============================================================

pos_weight = (
    background_pixels / oil_pixels
)

print()
print("=" * 70)
print("POTENTIAL BCE POS_WEIGHT")
print("=" * 70)

print()
print(
    f"pos_weight = {pos_weight:.4f}"
)

print()
print(
    "This value is only being calculated."
)

print(
    "We are NOT changing the training script yet."
)

print()
print("=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)