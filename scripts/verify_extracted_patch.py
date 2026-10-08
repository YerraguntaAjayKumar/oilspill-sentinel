import rasterio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

image_dir = Path("data/processed/patches/train/images")
mask_dir = Path("data/processed/patches/train/masks")

# Pick one known patch
image_path = sorted(image_dir.glob("*.tif"))[0]
mask_path = mask_dir / image_path.name


# ============================================================
# READ IMAGE
# ============================================================

with rasterio.open(image_path) as src:
    image = src.read(1)

    image_shape = image.shape
    image_dtype = image.dtype
    image_crs = src.crs
    image_transform = src.transform

    image_min = np.min(image)
    image_max = np.max(image)
    image_mean = np.mean(image)
    image_std = np.std(image)


# ============================================================
# READ MASK
# ============================================================

with rasterio.open(mask_path) as src:
    mask = src.read(1)

    mask_shape = mask.shape
    mask_dtype = mask.dtype
    mask_unique = np.unique(mask)

    mask_crs = src.crs
    mask_transform = src.transform


# ============================================================
# PRINT INFORMATION
# ============================================================

print("=" * 70)
print("EXTRACTED PATCH VERIFICATION")
print("=" * 70)

print()
print("IMAGE")
print("-" * 70)

print("File:", image_path)
print("Shape:", image_shape)
print("Data type:", image_dtype)

print("Minimum:", image_min)
print("Maximum:", image_max)
print("Mean:", image_mean)
print("Standard deviation:", image_std)

print()
print("MASK")
print("-" * 70)

print("File:", mask_path)
print("Shape:", mask_shape)
print("Data type:", mask_dtype)
print("Unique values:", mask_unique)

print()
print("GEOSPATIAL INFORMATION")
print("-" * 70)

print("Image CRS:", image_crs)
print("Mask CRS:", mask_crs)

print("Image transform:")
print(image_transform)

print()
print("Mask transform:")
print(mask_transform)

print()
print("VERIFICATION CHECKS")
print("-" * 70)

print(
    "Image shape correct:",
    image_shape == (512, 512)
)

print(
    "Mask shape correct:",
    mask_shape == (512, 512)
)

print(
    "Image dtype float32:",
    image_dtype == np.float32
)

print(
    "Mask contains only 0 and 1:",
    np.all(np.isin(mask_unique, [0, 1]))
)

print(
    "Image and mask CRS match:",
    image_crs == mask_crs
)

print(
    "Image and mask transform match:",
    image_transform == mask_transform
)


# ============================================================
# VISUALIZATION
# ============================================================

mask_binary = mask > 0

lower = np.percentile(image, 2)
upper = np.percentile(image, 98)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(
    image,
    cmap="gray",
    vmin=lower,
    vmax=upper
)

axes[0].set_title("SAR Patch")
axes[0].set_xlabel("Pixel")
axes[0].set_ylabel("Pixel")


axes[1].imshow(
    mask_binary,
    cmap="gray"
)

axes[1].set_title("Oil Mask")
axes[1].set_xlabel("Pixel")
axes[1].set_ylabel("Pixel")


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

axes[2].set_title("SAR + Oil Mask")
axes[2].set_xlabel("Pixel")
axes[2].set_ylabel("Pixel")


fig.suptitle(
    f"Extracted Patch Verification\n{image_path.name}",
    fontsize=16
)

plt.tight_layout()

output_path = Path(
    "results/extracted_patch_verification.png"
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