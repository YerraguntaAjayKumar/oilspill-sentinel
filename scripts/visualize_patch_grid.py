import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Rectangle


# ============================================================
# FILE PATHS
# ============================================================

image_path = Path(
    "data/raw/Radar_data/train/images/2018_08_21_.tif"
)

mask_path = Path(
    "data/raw/Radar_data/train/masks/2018_08_21_.tif"
)

output_path = Path(
    "results/2018_08_21_patch_grid.png"
)


# ============================================================
# SETTINGS
# ============================================================

PATCH_SIZE = 512


# ============================================================
# READ SAR IMAGE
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
# IMAGE INFORMATION
# ============================================================

height, width = image.shape

print()
print("=" * 60)
print("PATCH GRID ANALYSIS")
print("=" * 60)

print()
print("Image width:", width)
print("Image height:", height)

print("Patch size:", PATCH_SIZE)


# ============================================================
# CALCULATE NUMBER OF PATCHES
# ============================================================

num_rows = int(np.ceil(height / PATCH_SIZE))
num_cols = int(np.ceil(width / PATCH_SIZE))

print()
print("Number of patch rows:", num_rows)
print("Number of patch columns:", num_cols)

print(
    "Total possible patches:",
    num_rows * num_cols
)


# ============================================================
# DISPLAY RANGE
# ============================================================

lower = np.percentile(image, 2)
upper = np.percentile(image, 98)


# ============================================================
# CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(
    1,
    2,
    figsize=(18, 8)
)


# ============================================================
# SAR IMAGE
# ============================================================

axes[0].imshow(
    image,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[0].set_title(
    "SAR Image with 512 × 512 Patch Grid"
)


# ============================================================
# MASK
# ============================================================

axes[1].imshow(
    mask_binary,
    cmap="gray"
)

axes[1].set_title(
    "Oil Mask with 512 × 512 Patch Grid"
)


# ============================================================
# DRAW GRID
# ============================================================

for row in range(num_rows):

    for col in range(num_cols):

        x = col * PATCH_SIZE
        y = row * PATCH_SIZE

        width_patch = min(
            PATCH_SIZE,
            width - x
        )

        height_patch = min(
            PATCH_SIZE,
            height - y
        )

        rectangle1 = Rectangle(
            (x, y),
            width_patch,
            height_patch,
            fill=False,
            edgecolor="red",
            linewidth=0.8
        )

        rectangle2 = Rectangle(
            (x, y),
            width_patch,
            height_patch,
            fill=False,
            edgecolor="red",
            linewidth=0.8
        )

        axes[0].add_patch(rectangle1)
        axes[1].add_patch(rectangle2)


# ============================================================
# AXIS LABELS
# ============================================================

for ax in axes:

    ax.set_xlabel("Column / Pixel")
    ax.set_ylabel("Row / Pixel")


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

print()
print("Visualization saved to:")
print(output_path)

plt.show()