import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. File paths
# ============================================================

image_path = Path(
    "data/raw/Radar_data/train/images/2018_08_21_.tif"
)

mask_path = Path(
    "data/raw/Radar_data/train/masks/2018_08_21_.tif"
)

output_path = Path(
    "results/2018_08_21_visualization.png"
)


# ============================================================
# 2. Read SAR image
# ============================================================

with rasterio.open(image_path) as src:
    image = src.read(1)

    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print("CRS:", src.crs)


# ============================================================
# 3. Read mask
# ============================================================

with rasterio.open(mask_path) as src:
    mask = src.read(1)

    print("Mask shape:", mask.shape)
    print("Mask dtype:", mask.dtype)


# ============================================================
# 4. Convert mask to binary
# ============================================================

mask_binary = mask > 0


# ============================================================
# 5. Calculate statistics
# ============================================================

oil_pixels = np.sum(mask_binary)
total_pixels = mask_binary.size
oil_percentage = (oil_pixels / total_pixels) * 100

print()
print("========== MASK STATISTICS ==========")
print("Total pixels:", total_pixels)
print("Oil pixels:", oil_pixels)
print("Oil percentage:", oil_percentage)


# ============================================================
# 6. Improve SAR visualization
# ============================================================

# SAR contains extreme values.
# Percentile stretching makes the image easier for humans to see.

lower = np.percentile(image, 2)
upper = np.percentile(image, 98)

print()
print("========== DISPLAY RANGE ==========")
print("2nd percentile:", lower)
print("98th percentile:", upper)


# ============================================================
# 7. Create visualization
# ============================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 6)
)


# ------------------------------------------------------------
# Plot 1: SAR VV
# ------------------------------------------------------------

axes[0].imshow(
    image,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[0].set_title("Sentinel-1 SAR - VV")
axes[0].set_xlabel("Pixel")
axes[0].set_ylabel("Pixel")


# ------------------------------------------------------------
# Plot 2: Ground-truth mask
# ------------------------------------------------------------

axes[1].imshow(
    mask_binary,
    cmap="gray"
)

axes[1].set_title("Ground Truth Oil Mask")
axes[1].set_xlabel("Pixel")
axes[1].set_ylabel("Pixel")


# ------------------------------------------------------------
# Plot 3: Overlay
# ------------------------------------------------------------

axes[2].imshow(
    image,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[2].imshow(
    mask_binary,
    cmap="Reds",
    alpha=0.45
)

axes[2].set_title("SAR + Oil Mask Overlay")
axes[2].set_xlabel("Pixel")
axes[2].set_ylabel("Pixel")


# ============================================================
# 8. Overall title
# ============================================================

fig.suptitle(
    "Oil Spill Segmentation - 2018_08_21",
    fontsize=16
)

plt.tight_layout()


# ============================================================
# 9. Save result
# ============================================================

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print()
print("Visualization saved to:")
print(output_path)


# ============================================================
# 10. Show figure
# ============================================================

plt.show()