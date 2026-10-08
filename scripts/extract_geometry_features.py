import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

# --------------------------------------------------
# Paths
# --------------------------------------------------

INPUT_DIR = r"results\deep_sar_predictions\cleaned_geometry"
OUTPUT_FILE = r"results\deep_sar_predictions\geometry_features.csv"

# --------------------------------------------------
# Geometry feature extraction
# --------------------------------------------------

rows = []

files = sorted([
    f for f in os.listdir(INPUT_DIR)
    if f.endswith(".png")
])

print("Geometry Feature Extraction")
print("---------------------------")
print(f"Images found : {len(files)}")
print()

for filename in files:

    path = os.path.join(INPUT_DIR, filename)

    mask = np.array(Image.open(path).convert("L"))

    # Binary mask
    binary = mask > 0

    # Connected components
    labeled, num_regions = ndimage.label(binary)

    print(filename)
    print("-" * len(filename))
    print(f"Regions detected : {num_regions}")

    if num_regions == 0:
        print()
        continue

    objects = ndimage.find_objects(labeled)

    for region_id, region_slice in enumerate(objects, start=1):

        if region_slice is None:
            continue

        region_mask = labeled[region_slice] == region_id

        area = int(region_mask.sum())

        # Coordinates of the region pixels
        coords = np.argwhere(region_mask)

        # Convert local coordinates to image coordinates
        y_coords = coords[:, 0] + region_slice[0].start
        x_coords = coords[:, 1] + region_slice[1].start

        centroid_y = float(y_coords.mean())
        centroid_x = float(x_coords.mean())

        # Bounding box
        min_y = int(y_coords.min())
        max_y = int(y_coords.max())
        min_x = int(x_coords.min())
        max_x = int(x_coords.max())

        width = max_x - min_x + 1
        height = max_y - min_y + 1

        aspect_ratio = width / height if height > 0 else 0

        # --------------------------------------------------
        # Perimeter
        # --------------------------------------------------

        padded = np.pad(region_mask, 1, mode="constant")

        horizontal_edges = np.sum(
            padded[1:-1, 1:] != padded[1:-1, :-1]
        )

        vertical_edges = np.sum(
            padded[1:, 1:-1] != padded[:-1, 1:-1]
        )

        perimeter = float(horizontal_edges + vertical_edges)

        # Compactness
        if perimeter > 0:
            compactness = float(
                (4 * np.pi * area) / (perimeter ** 2)
            )
        else:
            compactness = 0.0

        # Does the region touch the 256x256 patch boundary?
        touches_edge = (
            min_x == 0
            or min_y == 0
            or max_x == 255
            or max_y == 255
        )

        rows.append({
            "image": filename.replace("_prediction.png", ""),
            "region_id": region_id,
            "area_pixels": area,
            "width_pixels": width,
            "height_pixels": height,
            "aspect_ratio": round(aspect_ratio, 4),
            "perimeter_pixels": round(perimeter, 2),
            "compactness": round(compactness, 4),
            "centroid_x": round(centroid_x, 2),
            "centroid_y": round(centroid_y, 2),
            "touches_edge": touches_edge
        })

        print(
            f"  Region {region_id}: "
            f"area={area}, "
            f"centroid=({centroid_x:.2f}, {centroid_y:.2f}), "
            f"edge={touches_edge}"
        )

    print()

# --------------------------------------------------
# Save CSV
# --------------------------------------------------

df = pd.DataFrame(rows)

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

df.to_csv(OUTPUT_FILE, index=False)

print("---------------------------")
print("Geometry extraction completed.")
print(f"Total regions : {len(df)}")
print(f"CSV saved to  : {os.path.abspath(OUTPUT_FILE)}")
print("---------------------------")
