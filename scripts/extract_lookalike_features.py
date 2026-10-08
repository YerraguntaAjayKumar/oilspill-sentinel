import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

# --------------------------------------------------
# Paths
# --------------------------------------------------

IMAGE_DIR = r"data\raw\deep_sar\images"
MASK_DIR = r"results\deep_sar_predictions\cleaned_geometry"

GEOMETRY_CSV = r"results\deep_sar_predictions\geometry_features.csv"
OUTPUT_FILE = r"results\deep_sar_predictions\lookalike_features.csv"

# --------------------------------------------------
# Load geometry information
# --------------------------------------------------

geometry_df = pd.read_csv(GEOMETRY_CSV)

rows = []

print("SAR Look-Alike Feature Extraction")
print("----------------------------------")
print(f"Regions available : {len(geometry_df)}")
print()

for _, geom in geometry_df.iterrows():

    geometry_name = str(geom["image"])

    # geometry_name example:
    # sentinel_100_cleaned.png

    # Remove .png
    stem = os.path.splitext(geometry_name)[0]

    # Remove _cleaned
    if stem.endswith("_cleaned"):
        base_name = stem[:-8]
    else:
        base_name = stem

    # Correct filenames
    image_name = base_name + ".png"
    mask_name = geometry_name

    image_path = os.path.join(IMAGE_DIR, image_name)
    mask_path = os.path.join(MASK_DIR, mask_name)

    region_id = int(geom["region_id"])

    if not os.path.exists(image_path):
        print(f"Skipping {image_name}: image not found")
        continue

    if not os.path.exists(mask_path):
        print(f"Skipping {mask_name}: mask not found")
        continue

    # --------------------------------------------------
    # Read original SAR image
    # --------------------------------------------------

    image = np.array(
        Image.open(image_path).convert("L")
    ).astype(np.float32)

    # Same normalization used by the U-Net
    if image.max() > 1:
        image = image / 255.0

    # --------------------------------------------------
    # Read cleaned prediction mask
    # --------------------------------------------------

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    binary = mask > 0

    # --------------------------------------------------
    # Connected components
    # --------------------------------------------------

    labeled, num_regions = ndimage.label(binary)

    if region_id > num_regions:
        print(
            f"Skipping {mask_name} region {region_id}: "
            f"region not found"
        )
        continue

    region_mask = labeled == region_id

    region_pixels = image[region_mask]

    if len(region_pixels) == 0:
        continue

    # --------------------------------------------------
    # Surrounding background
    # --------------------------------------------------

    dilated = ndimage.binary_dilation(
        region_mask,
        structure=np.ones((5, 5))
    )

    surrounding = dilated & ~region_mask

    background_pixels = image[surrounding]

    if len(background_pixels) == 0:
        background_pixels = image[~region_mask]

    # --------------------------------------------------
    # SAR intensity
    # --------------------------------------------------

    region_mean = float(np.mean(region_pixels))
    region_std = float(np.std(region_pixels))

    region_min = float(np.min(region_pixels))
    region_max = float(np.max(region_pixels))

    region_p10 = float(np.percentile(region_pixels, 10))
    region_p90 = float(np.percentile(region_pixels, 90))

    # --------------------------------------------------
    # Background statistics
    # --------------------------------------------------

    background_mean = float(np.mean(background_pixels))
    background_std = float(np.std(background_pixels))

    # --------------------------------------------------
    # Contrast
    # --------------------------------------------------

    dark_contrast = background_mean - region_mean

    absolute_contrast = abs(dark_contrast)

    # --------------------------------------------------
    # Texture variation
    # --------------------------------------------------

    coefficient_variation = (
        region_std / region_mean
        if region_mean != 0
        else 0.0
    )

    # --------------------------------------------------
    # Store features
    # --------------------------------------------------

    rows.append({
        "image": geometry_name,
        "region_id": region_id,

        # Geometry
        "area_pixels": int(geom["area_pixels"]),
        "width_pixels": int(geom["width_pixels"]),
        "height_pixels": int(geom["height_pixels"]),
        "aspect_ratio": float(geom["aspect_ratio"]),
        "perimeter_pixels": float(geom["perimeter_pixels"]),
        "compactness": float(geom["compactness"]),
        "centroid_x": float(geom["centroid_x"]),
        "centroid_y": float(geom["centroid_y"]),
        "touches_edge": bool(geom["touches_edge"]),

        # SAR intensity
        "sar_mean": round(region_mean, 6),
        "sar_std": round(region_std, 6),
        "sar_min": round(region_min, 6),
        "sar_max": round(region_max, 6),
        "sar_p10": round(region_p10, 6),
        "sar_p90": round(region_p90, 6),

        # Background
        "background_mean": round(background_mean, 6),
        "background_std": round(background_std, 6),

        # Contrast
        "dark_contrast": round(dark_contrast, 6),
        "absolute_contrast": round(absolute_contrast, 6),

        # Texture
        "coefficient_variation": round(
            coefficient_variation, 6
        )
    })

    print(
        f"{image_name} | "
        f"Region {region_id} | "
        f"Area: {int(geom['area_pixels'])} | "
        f"SAR mean: {region_mean:.4f} | "
        f"Contrast: {dark_contrast:.4f}"
    )

# --------------------------------------------------
# Save
# --------------------------------------------------

df = pd.DataFrame(rows)

df.to_csv(OUTPUT_FILE, index=False)

print()
print("----------------------------------")
print("Feature extraction completed.")
print(f"Regions processed : {len(df)}")
print()
print("Features generated:")
print("  Geometry")
print("  SAR intensity")
print("  Background statistics")
print("  SAR contrast")
print("  Texture variation")
print()
print(f"Output:")
print(os.path.abspath(OUTPUT_FILE))
print("----------------------------------")
