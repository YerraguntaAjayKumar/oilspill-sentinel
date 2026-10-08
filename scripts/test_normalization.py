import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# TRAINING STATISTICS
# ============================================================

TRAIN_MEAN = -22.79381512042389
TRAIN_STD = 4.4449169709643614


# ============================================================
# PATCH
# ============================================================

image_path = Path(
    "data/processed/patches/train/images/"
    "2018_08_21___r00_c00.tif"
)


# ============================================================
# READ SAR PATCH
# ============================================================

with rasterio.open(image_path) as src:
    image = src.read(1).astype(np.float32)


# ============================================================
# NORMALIZE
# ============================================================

normalized = (
    image - TRAIN_MEAN
) / TRAIN_STD


# ============================================================
# STATISTICS
# ============================================================

print("=" * 70)
print("NORMALIZATION TEST")
print("=" * 70)

print()
print("PATCH:", image_path.name)

print()
print("RAW SAR")
print("-" * 70)

print("Minimum:", np.min(image))
print("Maximum:", np.max(image))
print("Mean:", np.mean(image))
print("Standard deviation:", np.std(image))

print()
print("NORMALIZED SAR")
print("-" * 70)

print("Minimum:", np.min(normalized))
print("Maximum:", np.max(normalized))
print("Mean:", np.mean(normalized))
print("Standard deviation:", np.std(normalized))


# ============================================================
# VISUALIZATION
# ============================================================

raw_lower = np.percentile(image, 2)
raw_upper = np.percentile(image, 98)

norm_lower = np.percentile(normalized, 2)
norm_upper = np.percentile(normalized, 98)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)


axes[0].imshow(
    image,
    cmap="gray",
    vmin=raw_lower,
    vmax=raw_upper
)

axes[0].set_title("Raw SAR")


axes[1].imshow(
    normalized,
    cmap="gray",
    vmin=norm_lower,
    vmax=norm_upper
)

axes[1].set_title("Normalized SAR")


for ax in axes:
    ax.set_xlabel("Pixel")
    ax.set_ylabel("Pixel")


fig.suptitle(
    "Raw vs Normalized SAR",
    fontsize=16
)

plt.tight_layout()


output_path = Path(
    "results/raw_vs_normalized.png"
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

print()
print("Visualization saved to:")
print(output_path)

plt.show()