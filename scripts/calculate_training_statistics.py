import rasterio
import numpy as np
from pathlib import Path


# ============================================================
# PATH
# ============================================================

image_dir = Path(
    "data/processed/patches/train/images"
)


# ============================================================
# FIND TRAINING PATCHES
# ============================================================

image_paths = sorted(
    image_dir.glob("*.tif")
)

print("=" * 70)
print("TRAINING DATA STATISTICS")
print("=" * 70)

print()
print("Training patches:", len(image_paths))


# ============================================================
# ACCUMULATE STATISTICS
# ============================================================

total_pixels = 0
sum_values = 0.0
sum_squared_values = 0.0

global_min = np.inf
global_max = -np.inf


for index, image_path in enumerate(image_paths, start=1):

    with rasterio.open(image_path) as src:
        image = src.read(1).astype(np.float64)

    # Update pixel count
    total_pixels += image.size

    # Update sum
    sum_values += np.sum(image)

    # Update squared sum
    sum_squared_values += np.sum(image ** 2)

    # Update global minimum
    global_min = min(
        global_min,
        np.min(image)
    )

    # Update global maximum
    global_max = max(
        global_max,
        np.max(image)
    )

    if index % 50 == 0 or index == len(image_paths):
        print(
            f"Processed {index}/{len(image_paths)} patches"
        )


# ============================================================
# CALCULATE MEAN
# ============================================================

mean = sum_values / total_pixels


# ============================================================
# CALCULATE STANDARD DEVIATION
# ============================================================

variance = (
    sum_squared_values / total_pixels
) - (mean ** 2)

std = np.sqrt(variance)


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("FINAL TRAINING STATISTICS")
print("=" * 70)

print()
print("Total pixels:", total_pixels)

print("Global minimum:", global_min)
print("Global maximum:", global_max)

print("Mean:", mean)
print("Standard deviation:", std)

print()
print("=" * 70)
print("NORMALIZATION FORMULA")
print("=" * 70)

print()
print(
    f"x_normalized = (x - ({mean:.6f})) / {std:.6f}"
)

print()
print("These statistics will be used for ML preprocessing.")