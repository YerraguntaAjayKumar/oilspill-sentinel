import json
import glob
import os
import random
import subprocess
import tempfile

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw
from scipy import ndimage

ARCHIVE = r"data\raw\lookalike_phenomena\phenomena.rar"
JSON_DIR = r"data\raw\lookalike_phenomena\json"
OUTPUT_DIR = r"results\rf_dataset"

TARGET_CLASSES = {"BS", "LWA", "WS", "POW", "IW"}
PER_CLASS = 40
RANDOM_SEED = 42
EPSILON = 1e-8

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(RANDOM_SEED)

# --------------------------------------------------
# Load candidate polygons
# --------------------------------------------------

candidates = []

for json_file in glob.glob(os.path.join(JSON_DIR, "*.json")):
    with open(json_file, encoding="utf-8") as f:
        data = json.load(f)

    for shape in data.get("shapes", []):
        label = shape.get("label")
        points = shape.get("points", [])

        if label not in TARGET_CLASSES or len(points) < 3:
            continue

        candidates.append({
            "json_file": json_file,
            "image_stem": os.path.splitext(
                os.path.basename(json_file)
            )[0],
            "class_name": label,
            "points": points
        })

print("Total candidate regions:", len(candidates))

selected = []

for class_name in sorted(TARGET_CLASSES):
    items = [
        x for x in candidates
        if x["class_name"] == class_name
    ]
    random.shuffle(items)
    chosen = items[:PER_CLASS]
    selected.extend(chosen)
    print(f"{class_name}: selected {len(chosen)} / {len(items)}")

print("Total selected regions:", len(selected))

# --------------------------------------------------
# Feature helpers
# --------------------------------------------------

def calculate_perimeter(mask):
    """Count four-neighbour pixel-boundary edges."""
    horizontal = np.sum(mask[:, 1:] != mask[:, :-1])
    vertical = np.sum(mask[1:, :] != mask[:-1, :])

    # Include boundaries along the outer image edges.
    outer = (
        np.sum(mask[0, :]) +
        np.sum(mask[-1, :]) +
        np.sum(mask[:, 0]) +
        np.sum(mask[:, -1])
    )

    return float(horizontal + vertical + outer)


def extract_features(sar, mask, class_name, image_name, region_id):
    mask = np.asarray(mask, dtype=bool)

    area = int(mask.sum())
    if area < 5:
        return None

    ys, xs = np.where(mask)

    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)

    perimeter = calculate_perimeter(mask)
    compactness = (
        4.0 * np.pi * area / (perimeter ** 2)
        if perimeter > 0 else 0.0
    )

    region_values = sar[mask]

    # Local background ring, matching the oil-side method.
    dilated = ndimage.binary_dilation(
        mask,
        structure=np.ones((5, 5), dtype=bool)
    )
    ring = dilated & ~mask

    # If the region touches the image boundary and has no
    # surrounding ring, fall back to pixels outside the region.
    if ring.sum() < 5:
        ring = ~mask

    background_values = sar[ring]

    if len(background_values) == 0:
        return None

    region_mean = float(np.mean(region_values))
    region_std = float(np.std(region_values))
    region_min = float(np.min(region_values))
    region_max = float(np.max(region_values))
    region_p10 = float(np.percentile(region_values, 10))
    region_p90 = float(np.percentile(region_values, 90))

    background_mean = float(np.mean(background_values))
    background_std = float(np.std(background_values))

    scale = max(background_std, EPSILON)

    dark_contrast = background_mean - region_mean

    return {
        "image": image_name,
        "phenomenon_class": class_name,
        "region_id": region_id,

        "area_pixels": area,
        "width_pixels": width,
        "height_pixels": height,
        "aspect_ratio": width / max(height, 1),
        "perimeter_pixels": perimeter,
        "compactness": compactness,
        "centroid_x": float(xs.mean()),
        "centroid_y": float(ys.mean()),
        "touches_edge": bool(
            xs.min() == 0 or
            ys.min() == 0 or
            xs.max() == sar.shape[1] - 1 or
            ys.max() == sar.shape[0] - 1
        ),

        # Keep raw values for diagnostics, not as RF inputs.
        "sar_mean": region_mean,
        "sar_std": region_std,
        "sar_min": region_min,
        "sar_max": region_max,
        "sar_p10": region_p10,
        "sar_p90": region_p90,
        "background_mean": background_mean,
        "background_std": background_std,
        "dark_contrast": dark_contrast,
        "absolute_contrast": abs(dark_contrast),
        "coefficient_variation": (
            region_std / max(abs(region_mean), EPSILON)
        ),

        # Scale- and offset-resistant features.
        "relative_dark_contrast": dark_contrast / scale,
        "relative_std": region_std / scale,
        "relative_p10": (background_mean - region_p10) / scale,
        "relative_p90": (background_mean - region_p90) / scale,

        "label": 0
    }


# --------------------------------------------------
# Extract matching TIFFs and calculate features
# --------------------------------------------------

rows = []

with tempfile.TemporaryDirectory() as temp_dir:
    for i, item in enumerate(selected, 1):
        stem = item["image_stem"]
        archive_path = f"Image_Geo\\{stem}.tiff"

        result = subprocess.run(
            [
                r"C:\Program Files\7-Zip\7z.exe",
                "e",
                ARCHIVE,
                archive_path,
                f"-o{temp_dir}",
                "-y"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        tiff_path = os.path.join(temp_dir, f"{stem}.tiff")

        if result.returncode not in (0, 1) or not os.path.exists(tiff_path):
            print("SKIP TIFF:", stem)
            continue

        try:
            sar = tifffile.imread(tiff_path).astype(np.float32)
        except Exception as exc:
            print("SKIP READ:", stem, str(exc))
            continue
        finally:
            if os.path.exists(tiff_path):
                os.remove(tiff_path)

        if sar.shape != (256, 256):
            print("SKIP SIZE:", stem, sar.shape)
            continue

        # Rasterize the labelled polygon.
        mask_image = Image.new("L", (256, 256), 0)
        draw = ImageDraw.Draw(mask_image)

        polygon_points = [
            (float(x), float(y))
            for x, y in item["points"]
        ]
        draw.polygon(polygon_points, fill=1)

        region_mask = np.asarray(mask_image, dtype=bool)

        features = extract_features(
            sar=sar,
            mask=region_mask,
            class_name=item["class_name"],
            image_name=stem,
            region_id=i
        )

        if features is None:
            print("SKIP EMPTY/SMALL:", stem)
            continue

        rows.append(features)

        if i % 20 == 0:
            print(f"Processed {i}/{len(selected)}")

df = pd.DataFrame(rows)

output_file = os.path.join(
    OUTPUT_DIR,
    "hard_negative_features_v2.csv"
)
df.to_csv(output_file, index=False)

print()
print("DONE")
print("Regions extracted:", len(df))
print("Output:", output_file)

if len(df):
    print()
    print("Class distribution:")
    print(df["phenomenon_class"].value_counts().to_string())

    print()
    print("Relative-feature summary:")
    cols = [
        "relative_dark_contrast",
        "relative_std",
        "relative_p10",
        "relative_p90",
        "coefficient_variation"
    ]
    print(df[cols].describe().round(4).to_string())
