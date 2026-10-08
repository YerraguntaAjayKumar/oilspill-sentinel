import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

image_path = Path(
    "data/processed/patches/train/images/"
    "2018_08_21___r06_c01.tif"
)

mask_path = Path(
    "data/processed/patches/train/masks/"
    "2018_08_21___r06_c01.tif"
)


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


mask = mask > 0


# ============================================================
# AUGMENTATIONS
# ============================================================

# Original
image_original = image
mask_original = mask

# Horizontal flip
image_horizontal = np.fliplr(image)
mask_horizontal = np.fliplr(mask)

# Vertical flip
image_vertical = np.flipud(image)
mask_vertical = np.flipud(mask)

# 90-degree rotation
image_rotate90 = np.rot90(image, k=1)
mask_rotate90 = np.rot90(mask, k=1)


# ============================================================
# DISPLAY RANGE
# ============================================================

lower = np.percentile(image, 2)
upper = np.percentile(image, 98)


# ============================================================
# CREATE FIGURE
# ============================================================

fig, axes = plt.subplots(
    4,
    2,
    figsize=(12, 20)
)


# ============================================================
# ORIGINAL
# ============================================================

axes[0, 0].imshow(
    image_original,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[0, 0].set_title("Original SAR")

axes[0, 1].imshow(
    image_original,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[0, 1].imshow(
    mask_original,
    cmap="Reds",
    alpha=0.45
)

axes[0, 1].set_title("Original SAR + Mask")


# ============================================================
# HORIZONTAL FLIP
# ============================================================

axes[1, 0].imshow(
    image_horizontal,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[1, 0].set_title("Horizontal Flip")

axes[1, 1].imshow(
    image_horizontal,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[1, 1].imshow(
    mask_horizontal,
    cmap="Reds",
    alpha=0.45
)

axes[1, 1].set_title(
    "Horizontal Flip + Mask"
)


# ============================================================
# VERTICAL FLIP
# ============================================================

axes[2, 0].imshow(
    image_vertical,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[2, 0].set_title("Vertical Flip")

axes[2, 1].imshow(
    image_vertical,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[2, 1].imshow(
    mask_vertical,
    cmap="Reds",
    alpha=0.45
)

axes[2, 1].set_title(
    "Vertical Flip + Mask"
)


# ============================================================
# 90-DEGREE ROTATION
# ============================================================

axes[3, 0].imshow(
    image_rotate90,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[3, 0].set_title("90° Rotation")

axes[3, 1].imshow(
    image_rotate90,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[3, 1].imshow(
    mask_rotate90,
    cmap="Reds",
    alpha=0.45
)

axes[3, 1].set_title(
    "90° Rotation + Mask"
)


# ============================================================
# AXES
# ============================================================

for row in axes:
    for ax in row:
        ax.set_xlabel("Pixel")
        ax.set_ylabel("Pixel")


fig.suptitle(
    "SAR Data Augmentation Demonstration",
    fontsize=18
)

plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

output_path = Path(
    "results/augmentation_demo.png"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print("=" * 70)
print("AUGMENTATION DEMONSTRATION")
print("=" * 70)

print()
print("Patch:", image_path.name)

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)

print()
print("Original oil pixels:", np.sum(mask_original))
print(
    "Horizontal flip oil pixels:",
    np.sum(mask_horizontal)
)
print(
    "Vertical flip oil pixels:",
    np.sum(mask_vertical)
)
print(
    "90-degree rotation oil pixels:",
    np.sum(mask_rotate90)
)

print()
print("Visualization saved to:")
print(output_path)

plt.show()