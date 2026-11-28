import numpy as np
import tifffile
from pathlib import Path

base = Path("data/processed/patches/val")
masks = sorted((base / "masks").glob("*.tif"))

positive_patches = 0
empty_patches = 0
total_positive_pixels = 0
total_pixels = 0

for path in masks:
    mask = tifffile.imread(path)
    positive = int(np.count_nonzero(mask > 0))
    total_positive_pixels += positive
    total_pixels += mask.size

    if positive > 0:
        positive_patches += 1
    else:
        empty_patches += 1

print("VALIDATION MASK SUMMARY")
print("-" * 45)
print(f"Total patches: {len(masks)}")
print(f"Patches containing labelled oil: {positive_patches}")
print(f"Empty patches: {empty_patches}")
print(f"Total labelled positive pixels: {total_positive_pixels}")
print(f"Total pixels: {total_pixels}")
print(f"Overall positive pixel percentage: {100 * total_positive_pixels / max(total_pixels, 1):.6f}%")
