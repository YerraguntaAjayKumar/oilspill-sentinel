import rasterio
import numpy as np
from pathlib import Path


# ============================================================
# FILE PATHS
# ============================================================

image_path = Path(
    "data/raw/Radar_data/train/images/2018_08_21_.tif"
)

mask_path = Path(
    "data/raw/Radar_data/train/masks/2018_08_21_.tif"
)


# ============================================================
# SETTINGS
# ============================================================

PATCH_SIZE = 512


# ============================================================
# READ IMAGE
# ============================================================

with rasterio.open(image_path) as src:
    image = src.read(1)


# ============================================================
# READ MASK
# ============================================================

with rasterio.open(mask_path) as src:
    mask = src.read(1)


mask_binary = mask > 0


# ============================================================
# IMAGE SIZE
# ============================================================

height, width = image.shape

num_rows = int(np.ceil(height / PATCH_SIZE))
num_cols = int(np.ceil(width / PATCH_SIZE))


# ============================================================
# STORAGE
# ============================================================

patch_results = []


# ============================================================
# ANALYZE EACH PATCH
# ============================================================

for patch_row in range(num_rows):

    for patch_col in range(num_cols):

        row_start = patch_row * PATCH_SIZE
        row_end = min(
            row_start + PATCH_SIZE,
            height
        )

        col_start = patch_col * PATCH_SIZE
        col_end = min(
            col_start + PATCH_SIZE,
            width
        )

        mask_patch = mask_binary[
            row_start:row_end,
            col_start:col_end
        ]

        total_pixels = mask_patch.size

        oil_pixels = np.sum(mask_patch)

        oil_percentage = (
            oil_pixels / total_pixels
        ) * 100

        contains_oil = oil_pixels > 0

        patch_results.append(
            {
                "patch_row": patch_row,
                "patch_col": patch_col,
                "row_start": row_start,
                "row_end": row_end,
                "col_start": col_start,
                "col_end": col_end,
                "oil_pixels": int(oil_pixels),
                "total_pixels": int(total_pixels),
                "oil_percentage": oil_percentage,
                "contains_oil": contains_oil
            }
        )


# ============================================================
# PRINT SUMMARY
# ============================================================

total_patches = len(patch_results)

oil_patches = sum(
    result["contains_oil"]
    for result in patch_results
)

background_only_patches = (
    total_patches - oil_patches
)


print()
print("=" * 70)
print("PATCH OIL DISTRIBUTION ANALYSIS")
print("=" * 70)

print()
print("Patch size:", PATCH_SIZE)

print("Image size:", width, "×", height)

print("Total patches:", total_patches)

print()
print("Patches containing oil:", oil_patches)

print("Background-only patches:", background_only_patches)

print()

print("=" * 70)
print("PATCH DETAILS")
print("=" * 70)

print()

for result in patch_results:

    print(
        f"Patch "
        f"({result['patch_row']:2d}, "
        f"{result['patch_col']:2d}) | "
        f"Oil pixels: "
        f"{result['oil_pixels']:7d} | "
        f"Oil %: "
        f"{result['oil_percentage']:7.3f}% | "
        f"Oil present: "
        f"{result['contains_oil']}"
    )


# ============================================================
# OIL PERCENTAGE STATISTICS
# ============================================================

oil_percentages = np.array(
    [
        result["oil_percentage"]
        for result in patch_results
    ]
)

print()
print("=" * 70)
print("OIL PERCENTAGE STATISTICS")
print("=" * 70)

print()

print(
    "Minimum oil %:",
    np.min(oil_percentages)
)

print(
    "Maximum oil %:",
    np.max(oil_percentages)
)

print(
    "Mean oil %:",
    np.mean(oil_percentages)
)

print(
    "Median oil %:",
    np.median(oil_percentages)
)