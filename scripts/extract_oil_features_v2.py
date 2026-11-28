import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

IMAGE_DIR = r"data\raw\deep_sar\images"
MASK_DIR = r"results\deep_sar_predictions\cleaned_geometry"
OUTPUT_DIR = r"results\rf_dataset"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "oil_features_v2.csv")

EPSILON = 1e-8
os.makedirs(OUTPUT_DIR, exist_ok=True)


def calculate_perimeter(mask):
    horizontal = np.sum(mask[:, 1:] != mask[:, :-1])
    vertical = np.sum(mask[1:, :] != mask[:-1, :])
    outer = (
        np.sum(mask[0, :]) +
        np.sum(mask[-1, :]) +
        np.sum(mask[:, 0]) +
        np.sum(mask[:, -1])
    )
    return float(horizontal + vertical + outer)


rows = []

for mask_name in sorted(os.listdir(MASK_DIR)):
    if not mask_name.endswith("_cleaned.png"):
        continue

    image_name = mask_name[:-len("_cleaned.png")] + ".png"
    image_path = os.path.join(IMAGE_DIR, image_name)
    mask_path = os.path.join(MASK_DIR, mask_name)

    if not os.path.exists(image_path):
        print("Skipping missing image:", image_name)
        continue

    image = np.asarray(
        Image.open(image_path).convert("L"),
        dtype=np.float32
    ) / 255.0

    binary = np.asarray(
        Image.open(mask_path).convert("L")
    ) > 0

    labeled, count = ndimage.label(binary)

    for region_id in range(1, count + 1):
        region_mask = labeled == region_id
        area = int(region_mask.sum())

        if area < 5:
            continue

        ys, xs = np.where(region_mask)
        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)

        perimeter = calculate_perimeter(region_mask)
        compactness = (
            4.0 * np.pi * area / perimeter**2
            if perimeter > 0 else 0.0
        )

        dilated = ndimage.binary_dilation(
            region_mask,
            structure=np.ones((5, 5), dtype=bool)
        )
        ring = dilated & ~region_mask

        if ring.sum() < 5:
            ring = ~region_mask

        values = image[region_mask]
        background = image[ring]

        if len(values) == 0 or len(background) == 0:
            continue

        region_mean = float(values.mean())
        region_std = float(values.std())
        region_min = float(values.min())
        region_max = float(values.max())
        region_p10 = float(np.percentile(values, 10))
        region_p90 = float(np.percentile(values, 90))

        background_mean = float(background.mean())
        background_std = float(background.std())

        # A scale floor expressed in normalized image units.
        scale_floor = 0.01
        scale = max(background_std, scale_floor)
        contrast = background_mean - region_mean

        rows.append({
            "image": mask_name,
            "phenomenon_class": "OIL",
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
                xs.min() == 0 or ys.min() == 0 or
                xs.max() == image.shape[1] - 1 or
                ys.max() == image.shape[0] - 1
            ),
            "sar_mean": region_mean,
            "sar_std": region_std,
            "sar_min": region_min,
            "sar_max": region_max,
            "sar_p10": region_p10,
            "sar_p90": region_p90,
            "background_mean": background_mean,
            "background_std": background_std,
            "dark_contrast": contrast,
            "absolute_contrast": abs(contrast),
            "coefficient_variation": (
                region_std / max(abs(region_mean), EPSILON)
            ),
            "relative_dark_contrast": contrast / scale,
            "relative_std": region_std / scale,
            "relative_p10": (background_mean - region_p10) / scale,
            "relative_p90": (background_mean - region_p90) / scale,
            "label": 1
        })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_FILE, index=False)

print()
print("Oil feature extraction complete")
print("Regions:", len(df))
print("Images:", df["image"].nunique() if len(df) else 0)
print("Output:", OUTPUT_FILE)

if len(df):
    cols = [
        "relative_dark_contrast",
        "relative_std",
        "relative_p10",
        "relative_p90",
        "coefficient_variation"
    ]
    print()
    print(df[cols].describe().round(4).to_string())
