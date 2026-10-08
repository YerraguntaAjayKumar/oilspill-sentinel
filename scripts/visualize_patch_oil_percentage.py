import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

image_path = Path(
    "data/raw/Radar_data/train/images/2018_08_21_.tif"
)

mask_path = Path(
    "data/raw/Radar_data/train/masks/2018_08_21_.tif"
)

output_path = Path(
    "results/2018_08_21_patch_oil_percentage.png"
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
# IMAGE DIMENSIONS
# ============================================================

height, width = image.shape

num_rows = int(np.ceil(height / PATCH_SIZE))
num_cols = int(np.ceil(width / PATCH_SIZE))


# ============================================================
# CALCULATE PATCH OIL PERCENTAGES
# ============================================================

patch_percentages = np.zeros(
    (num_rows, num_cols),
    dtype=float
)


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

        patch_percentages[
            patch_row,
            patch_col
        ] = oil_percentage


# ============================================================
# PRINT SUMMARY
# ============================================================

print()
print("=" * 70)
print("PATCH OIL PERCENTAGE VISUALIZATION")
print("=" * 70)

print()

print("Image size:", width, "×", height)
print("Patch size:", PATCH_SIZE)
print("Patch rows:", num_rows)
print("Patch columns:", num_cols)
print("Total patches:", num_rows * num_cols)

print()

print("Maximum patch oil %:",
      np.max(patch_percentages))

print("Mean patch oil %:",
      np.mean(patch_percentages))

print()


# ============================================================
# DISPLAY RANGE FOR SAR IMAGE
# ============================================================

lower = np.percentile(image, 2)
upper = np.percentile(image, 98)


# ============================================================
# CREATE FIGURE
# ============================================================

fig, ax = plt.subplots(
    figsize=(16, 11)
)


# ============================================================
# DISPLAY SAR IMAGE
# ============================================================

ax.imshow(
    image,
    cmap="gray",
    vmin=lower,
    vmax=upper
)


# ============================================================
# DRAW PATCH GRID + LABELS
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

        oil_percentage = patch_percentages[
            patch_row,
            patch_col
        ]

        # Draw patch boundary
        rectangle = plt.Rectangle(
            (
                col_start,
                row_start
            ),
            col_end - col_start,
            row_end - row_start,
            fill=False,
            edgecolor="yellow",
            linewidth=1
        )

        ax.add_patch(rectangle)

        # Center of patch
        center_x = (
            col_start + col_end
        ) / 2

        center_y = (
            row_start + row_end
        ) / 2

        # Label
        ax.text(
            center_x,
            center_y,
            f"{oil_percentage:.2f}%",
            ha="center",
            va="center",
            fontsize=8,
            color="red",
            fontweight="bold",
            bbox=dict(
                facecolor="white",
                alpha=0.65,
                edgecolor="none",
                pad=2
            )
        )


# ============================================================
# TITLES AND LABELS
# ============================================================

ax.set_title(
    "Oil Percentage in Each 512×512 Patch\n"
    "2018_08_21 Sentinel-1 SAR",
    fontsize=16
)

ax.set_xlabel("Pixel Column")
ax.set_ylabel("Pixel Row")


# ============================================================
# SAVE
# ============================================================

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.tight_layout()

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print("Visualization saved to:")
print(output_path)

plt.show()