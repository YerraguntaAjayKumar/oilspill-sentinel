import rasterio
import numpy as np
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

image_dir = Path(
    "data/raw/Radar_data/train/images"
)

mask_dir = Path(
    "data/raw/Radar_data/train/masks"
)


# ============================================================
# FIND ALL IMAGE FILES
# ============================================================

image_files = sorted(
    image_dir.glob("*.tif")
)


# ============================================================
# CHECK WHETHER FILES EXIST
# ============================================================

print()
print("=" * 80)
print("TRAINING SCENE ANALYSIS")
print("=" * 80)

print()

print("Image directory:")
print(image_dir)

print()

print("Number of image files:", len(image_files))

print()


# ============================================================
# ANALYZE EACH SCENE
# ============================================================

scene_results = []


for image_path in image_files:

    mask_path = mask_dir / image_path.name

    print("-" * 80)
    print("Scene:", image_path.name)

    # --------------------------------------------------------
    # Check mask
    # --------------------------------------------------------

    if not mask_path.exists():

        print("WARNING: Matching mask not found!")

        continue

    # --------------------------------------------------------
    # Read image metadata
    # --------------------------------------------------------

    with rasterio.open(image_path) as src:

        width = src.width
        height = src.height

        bands = src.count

        dtype = src.dtypes[0]

        crs = src.crs

        transform = src.transform

        pixel_width = abs(transform.a)
        pixel_height = abs(transform.e)

        image = src.read(1)

    # --------------------------------------------------------
    # Read mask
    # --------------------------------------------------------

    with rasterio.open(mask_path) as src:

        mask = src.read(1)

        mask_width = src.width
        mask_height = src.height

        mask_crs = src.crs

    # --------------------------------------------------------
    # Convert mask to binary
    # --------------------------------------------------------

    mask_binary = mask > 0

    # --------------------------------------------------------
    # Pixel statistics
    # --------------------------------------------------------

    total_pixels = mask_binary.size

    oil_pixels = int(
        np.sum(mask_binary)
    )

    background_pixels = (
        total_pixels - oil_pixels
    )

    oil_percentage = (
        oil_pixels / total_pixels
    ) * 100

    background_percentage = (
        background_pixels / total_pixels
    ) * 100

    # --------------------------------------------------------
    # Area calculation
    # --------------------------------------------------------

    pixel_area_m2 = (
        pixel_width * pixel_height
    )

    oil_area_m2 = (
        oil_pixels * pixel_area_m2
    )

    oil_area_km2 = (
        oil_area_m2 / 1_000_000
    )

    # --------------------------------------------------------
    # Image intensity statistics
    # --------------------------------------------------------

    image_min = float(
        np.min(image)
    )

    image_max = float(
        np.max(image)
    )

    image_mean = float(
        np.mean(image)
    )

    image_std = float(
        np.std(image)
    )

    # --------------------------------------------------------
    # Bounding box of oil
    # --------------------------------------------------------

    oil_positions = np.where(
        mask_binary
    )

    if oil_pixels > 0:

        min_row = int(
            np.min(oil_positions[0])
        )

        max_row = int(
            np.max(oil_positions[0])
        )

        min_col = int(
            np.min(oil_positions[1])
        )

        max_col = int(
            np.max(oil_positions[1])
        )

        bbox_width_pixels = (
            max_col - min_col + 1
        )

        bbox_height_pixels = (
            max_row - min_row + 1
        )

        bbox_width_km = (
            bbox_width_pixels * pixel_width
        ) / 1000

        bbox_height_km = (
            bbox_height_pixels * pixel_height
        ) / 1000

    else:

        min_row = None
        max_row = None
        min_col = None
        max_col = None

        bbox_width_pixels = 0
        bbox_height_pixels = 0

        bbox_width_km = 0
        bbox_height_km = 0

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    result = {

        "filename": image_path.name,

        "width": width,

        "height": height,

        "bands": bands,

        "dtype": dtype,

        "crs": str(crs),

        "pixel_width_m": pixel_width,

        "pixel_height_m": pixel_height,

        "total_pixels": total_pixels,

        "oil_pixels": oil_pixels,

        "oil_percentage": oil_percentage,

        "oil_area_km2": oil_area_km2,

        "image_min": image_min,

        "image_max": image_max,

        "image_mean": image_mean,

        "image_std": image_std,

        "bbox_width_km": bbox_width_km,

        "bbox_height_km": bbox_height_km

    }

    scene_results.append(result)

    # --------------------------------------------------------
    # Print scene information
    # --------------------------------------------------------

    print()
    print("Image dimensions:")
    print(
        f"  {width} × {height}"
    )

    print()
    print("Bands:")
    print(
        f"  {bands}"
    )

    print()
    print("Data type:")
    print(
        f"  {dtype}"
    )

    print()
    print("CRS:")
    print(
        f"  {crs}"
    )

    print()
    print("Pixel size:")
    print(
        f"  {pixel_width} × {pixel_height} meters"
    )

    print()
    print("Total pixels:")
    print(
        f"  {total_pixels:,}"
    )

    print()
    print("Oil pixels:")
    print(
        f"  {oil_pixels:,}"
    )

    print()
    print("Oil percentage:")
    print(
        f"  {oil_percentage:.4f}%"
    )

    print()
    print("Oil area:")
    print(
        f"  {oil_area_km2:.4f} km²"
    )

    print()
    print("Oil bounding box:")
    print(
        f"  {bbox_width_pixels} × "
        f"{bbox_height_pixels} pixels"
    )

    print(
        f"  {bbox_width_km:.2f} × "
        f"{bbox_height_km:.2f} km"
    )

    print()
    print("SAR intensity:")
    print(
        f"  Min:  {image_min:.4f}"
    )

    print(
        f"  Max:  {image_max:.4f}"
    )

    print(
        f"  Mean: {image_mean:.4f}"
    )

    print(
        f"  Std:  {image_std:.4f}"
    )


# ============================================================
# SUMMARY TABLE
# ============================================================

print()
print()
print("=" * 80)
print("TRAINING SCENE SUMMARY")
print("=" * 80)

print()

print(
    f"{'Scene':35} "
    f"{'Size':15} "
    f"{'Oil %':10} "
    f"{'Oil Area km²':15}"
)

print("-" * 80)


for result in scene_results:

    size = (
        f"{result['width']}×"
        f"{result['height']}"
    )

    print(
        f"{result['filename'][:35]:35} "
        f"{size:15} "
        f"{result['oil_percentage']:9.4f} "
        f"{result['oil_area_km2']:14.4f}"
    )


# ============================================================
# OVERALL STATISTICS
# ============================================================

if scene_results:

    oil_percentages = np.array(
        [
            result["oil_percentage"]
            for result in scene_results
        ]
    )

    oil_areas = np.array(
        [
            result["oil_area_km2"]
            for result in scene_results
        ]
    )

    print()
    print("=" * 80)
    print("OVERALL TRAINING DATA STATISTICS")
    print("=" * 80)

    print()

    print(
        "Number of scenes:",
        len(scene_results)
    )

    print()

    print(
        "Minimum scene oil %:",
        f"{np.min(oil_percentages):.4f}%"
    )

    print(
        "Maximum scene oil %:",
        f"{np.max(oil_percentages):.4f}%"
    )

    print(
        "Mean scene oil %:",
        f"{np.mean(oil_percentages):.4f}%"
    )

    print(
        "Median scene oil %:",
        f"{np.median(oil_percentages):.4f}%"
    )

    print()

    print(
        "Minimum oil area:",
        f"{np.min(oil_areas):.4f} km²"
    )

    print(
        "Maximum oil area:",
        f"{np.max(oil_areas):.4f} km²"
    )

    print(
        "Mean oil area:",
        f"{np.mean(oil_areas):.4f} km²"
    )

    print()

    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)