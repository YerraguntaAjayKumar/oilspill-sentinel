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

ARCHIVE = r"data\raw\lookalike_phenomena\phenomena.rar"
JSON_DIR = r"data\raw\lookalike_phenomena\json"
OUTPUT_DIR = r"results\rf_dataset"

TARGET_CLASSES = {"BS", "LWA", "WS", "POW", "IW"}
PER_CLASS = 40
RANDOM_SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(RANDOM_SEED)

candidates = []

for json_file in glob.glob(os.path.join(JSON_DIR, "*.json")):
    with open(json_file, encoding="utf-8") as f:
        data = json.load(f)

    for shape in data.get("shapes", []):
        label = shape.get("label")

        if label not in TARGET_CLASSES:
            continue

        points = shape.get("points", [])

        if len(points) < 3:
            continue

        candidates.append({
            "json_file": json_file,
            "image_stem": os.path.splitext(os.path.basename(json_file))[0],
            "class_name": label,
            "points": points
        })

print("Total candidate regions:", len(candidates))

selected = []

for class_name in sorted(TARGET_CLASSES):
    items = [x for x in candidates if x["class_name"] == class_name]
    random.shuffle(items)
    chosen = items[:PER_CLASS]
    selected.extend(chosen)
    print(f"{class_name}: selected {len(chosen)} / {len(items)}")

print("Total selected regions:", len(selected))

rows = []

with tempfile.TemporaryDirectory() as temp_dir:

    for i, item in enumerate(selected, 1):

        stem = item["image_stem"]

        tiff_archive_path = f"Image_Geo\\{stem}.tiff"

        subprocess.run(
            [
                r"C:\Program Files\7-Zip\7z.exe",
                "e",
                ARCHIVE,
                tiff_archive_path,
                f"-o{temp_dir}",
                "-y"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )

        tiff_output = os.path.join(temp_dir, f"{stem}.tiff")

        if not os.path.exists(tiff_output):
            print("SKIP TIFF:", stem)
            continue

        sar = tifffile.imread(tiff_output).astype(np.float32)

        if sar.shape != (256, 256):
            print("SKIP SIZE:", stem, sar.shape)
            continue

        mask_img = Image.new("L", (256, 256), 0)
        draw = ImageDraw.Draw(mask_img)

        polygon_points = [
            (float(x), float(y))
            for x, y in item["points"]
        ]

        draw.polygon(polygon_points, fill=1)

        region_mask = np.array(mask_img, dtype=bool)

        if region_mask.sum() < 5:
            print("SKIP SMALL REGION:", stem)
            continue

        values = sar[region_mask]
        outside = sar[~region_mask]

        if len(outside) == 0:
            continue

        area = int(region_mask.sum())

        ys, xs = np.where(region_mask)

        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)

        horizontal_edges = np.sum(
            region_mask[:, 1:] != region_mask[:, :-1]
        )

        vertical_edges = np.sum(
            region_mask[1:, :] != region_mask[:-1, :]
        )

        perimeter = float(horizontal_edges + vertical_edges)

        compactness = (
            (4 * np.pi * area) / (perimeter ** 2)
            if perimeter > 0 else 0
        )

        sar_mean = float(np.mean(values))
        sar_std = float(np.std(values))
        sar_min = float(np.min(values))
        sar_max = float(np.max(values))
        sar_p10 = float(np.percentile(values, 10))
        sar_p90 = float(np.percentile(values, 90))

        bg_mean = float(np.mean(outside))
        bg_std = float(np.std(outside))

        dark_contrast = bg_mean - sar_mean
        absolute_contrast = abs(dark_contrast)

        coefficient_variation = (
            sar_std / abs(sar_mean)
            if abs(sar_mean) > 1e-8 else 0
        )

        rows.append({
            "image": stem,
            "phenomenon_class": item["class_name"],
            "region_id": i,
            "area_pixels": area,
            "width_pixels": width,
            "height_pixels": height,
            "aspect_ratio": width / height,
            "perimeter_pixels": perimeter,
            "compactness": compactness,
            "centroid_x": float(xs.mean()),
            "centroid_y": float(ys.mean()),
            "touches_edge": bool(
                xs.min() == 0 or
                ys.min() == 0 or
                xs.max() == 255 or
                ys.max() == 255
            ),
            "sar_mean": sar_mean,
            "sar_std": sar_std,
            "sar_min": sar_min,
            "sar_max": sar_max,
            "sar_p10": sar_p10,
            "sar_p90": sar_p90,
            "background_mean": bg_mean,
            "background_std": bg_std,
            "dark_contrast": dark_contrast,
            "absolute_contrast": absolute_contrast,
            "coefficient_variation": coefficient_variation,
            "label": 0
        })

        if i % 20 == 0:
            print(f"Processed {i}/{len(selected)}")

df = pd.DataFrame(rows)

output_file = os.path.join(
    OUTPUT_DIR,
    "hard_negative_features.csv"
)

df.to_csv(output_file, index=False)

print()
print("DONE")
print("Regions extracted:", len(df))
print("Output:", output_file)

if len(df):
    print()
    print("Class distribution:")
    print(df["phenomenon_class"].value_counts())
