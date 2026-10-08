import rasterio
import numpy as np
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_DIR = Path("data/raw/Radar_data/train/images")
MASK_DIR = Path("data/raw/Radar_data/train/masks")

PATCH_SIZE = 512


# ============================================================
# FUNCTION TO ANALYZE ONE SCENE
# ============================================================

def analyze_scene(image_path, mask_path):

    with rasterio.open(image_path) as src:
        image = src.read(1)

    with rasterio.open(mask_path) as src:
        mask = src.read(1)

    height, width = image.shape

    # Number of patches
    num_rows = int(np.ceil(height / PATCH_SIZE))
    num_cols = int(np.ceil(width / PATCH_SIZE))

    total_patches = 0
    oil_patches = 0
    background_patches = 0

    oil_percentages = []

    # Track edge patches separately
    edge_patches = 0
    edge_oil_patches = 0

    for row in range(num_rows):

        for col in range(num_cols):

            # Pixel coordinates
            y_start = row * PATCH_SIZE
            y_end = min(y_start + PATCH_SIZE, height)

            x_start = col * PATCH_SIZE
            x_end = min(x_start + PATCH_SIZE, width)

            image_patch = image[y_start:y_end, x_start:x_end]
            mask_patch = mask[y_start:y_end, x_start:x_end]

            # Convert mask to binary
            mask_binary = mask_patch > 0

            total_pixels = mask_binary.size
            oil_pixels = np.sum(mask_binary)

            oil_percentage = (oil_pixels / total_pixels) * 100

            oil_percentages.append(oil_percentage)

            total_patches += 1

            if oil_pixels > 0:
                oil_patches += 1
            else:
                background_patches += 1

            # Check if this is a partial edge patch
            patch_height = y_end - y_start
            patch_width = x_end - x_start

            is_edge_patch = (
                patch_height < PATCH_SIZE
                or patch_width < PATCH_SIZE
            )

            if is_edge_patch:

                edge_patches += 1

                if oil_pixels > 0:
                    edge_oil_patches += 1

    oil_percentages = np.array(oil_percentages)

    return {
        "filename": image_path.name,
        "width": width,
        "height": height,
        "total_patches": total_patches,
        "oil_patches": oil_patches,
        "background_patches": background_patches,
        "oil_patch_percentage": (oil_patches / total_patches) * 100,
        "max_oil_percentage": np.max(oil_percentages),
        "mean_oil_percentage": np.mean(oil_percentages),
        "median_oil_percentage": np.median(oil_percentages),
        "edge_patches": edge_patches,
        "edge_oil_patches": edge_oil_patches,
    }


# ============================================================
# FIND ALL TRAINING SCENES
# ============================================================

image_files = sorted(IMAGE_DIR.glob("*.tif"))

print()
print("=" * 100)
print("ALL TRAINING SCENES - PATCH ANALYSIS")
print("=" * 100)

print()
print("Patch size:", PATCH_SIZE)
print("Number of scenes:", len(image_files))


# ============================================================
# ANALYZE ALL SCENES
# ============================================================

results = []

for image_path in image_files:

    mask_path = MASK_DIR / image_path.name

    if not mask_path.exists():

        print()
        print("WARNING: Mask not found for:", image_path.name)
        continue

    result = analyze_scene(image_path, mask_path)

    results.append(result)


# ============================================================
# PRINT SCENE-BY-SCENE RESULTS
# ============================================================

print()
print("-" * 100)

print(
    f"{'Scene':<25}"
    f"{'Size':<15}"
    f"{'Total':<10}"
    f"{'Oil':<10}"
    f"{'Background':<12}"
    f"{'Oil Patch %':<12}"
    f"{'Max Oil %':<12}"
    f"{'Edge':<10}"
    f"{'Edge Oil':<10}"
)

print("-" * 100)


for r in results:

    size = f"{r['width']}x{r['height']}"

    print(
        f"{r['filename']:<25}"
        f"{size:<15}"
        f"{r['total_patches']:<10}"
        f"{r['oil_patches']:<10}"
        f"{r['background_patches']:<12}"
        f"{r['oil_patch_percentage']:<12.2f}"
        f"{r['max_oil_percentage']:<12.2f}"
        f"{r['edge_patches']:<10}"
        f"{r['edge_oil_patches']:<10}"
    )


# ============================================================
# OVERALL STATISTICS
# ============================================================

total_patches = sum(r["total_patches"] for r in results)
total_oil_patches = sum(r["oil_patches"] for r in results)
total_background_patches = sum(
    r["background_patches"] for r in results
)

total_edge_patches = sum(
    r["edge_patches"] for r in results
)

total_edge_oil_patches = sum(
    r["edge_oil_patches"] for r in results
)


all_mean_oil = np.mean(
    [r["mean_oil_percentage"] for r in results]
)

all_median_oil = np.median(
    [r["median_oil_percentage"] for r in results]
)

all_max_oil = np.max(
    [r["max_oil_percentage"] for r in results]
)


print()
print("=" * 100)
print("OVERALL PATCH STATISTICS")
print("=" * 100)

print()
print("Total scenes:", len(results))
print("Total patches:", total_patches)
print("Oil-containing patches:", total_oil_patches)
print("Background-only patches:", total_background_patches)

print(
    "Oil-containing patch percentage:",
    f"{(total_oil_patches / total_patches) * 100:.2f}%"
)

print()
print("Average scene patch oil percentage:", f"{all_mean_oil:.4f}%")
print("Median scene patch oil percentage:", f"{all_median_oil:.4f}%")
print("Maximum patch oil percentage:", f"{all_max_oil:.4f}%")

print()
print("Partial edge patches:", total_edge_patches)
print("Partial edge patches containing oil:", total_edge_oil_patches)

print()
print("=" * 100)
print("ANALYSIS COMPLETE")
print("=" * 100)