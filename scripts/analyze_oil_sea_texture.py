import os
import numpy as np
import pandas as pd

from PIL import Image
from scipy import ndimage


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_ROOT = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "oilspill-detection-dataset-lfs"
)

IMAGE_DIR = os.path.join(DATASET_ROOT, "IMAGES", "IMG-RGB")
MASK_DIR = os.path.join(DATASET_ROOT, "IMAGES", "LABELS-1D")

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "cantarell_histmatch_experiment"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "oil_sea_texture_analysis.csv"
)


# --------------------------------------------------
# Images selected for our investigation
# --------------------------------------------------

IMAGE_NAMES = [
    "IMG_26_TILE_001",
    "IMG_26_TILE_003",
    "IMG_07_TILE_004",
    "IMG_17_TILE_006",
    "IMG_07_TILE_001",
    "IMG_07_TILE_003",
]


# --------------------------------------------------
# Calculate four texture features
# --------------------------------------------------

def calculate_texture_features(image):

    image = image.astype(np.float32)

    # 1. Local standard deviation (7x7 window)
    local_mean = ndimage.uniform_filter(
        image,
        size=7,
        mode="reflect"
    )

    local_mean_squared = ndimage.uniform_filter(
        image ** 2,
        size=7,
        mode="reflect"
    )

    local_variance = np.maximum(
        local_mean_squared - local_mean ** 2,
        0
    )

    local_std = np.sqrt(local_variance)

    # 2. Local contrast: maximum minus minimum (7x7)
    local_max = ndimage.maximum_filter(
        image,
        size=7,
        mode="reflect"
    )

    local_min = ndimage.minimum_filter(
        image,
        size=7,
        mode="reflect"
    )

    local_contrast = local_max - local_min

    # 3. Gradient magnitude using Sobel filters
    gradient_x = ndimage.sobel(
        image,
        axis=1,
        mode="reflect"
    )

    gradient_y = ndimage.sobel(
        image,
        axis=0,
        mode="reflect"
    )

    gradient_magnitude = np.hypot(
        gradient_x,
        gradient_y
    )

    # 4. Average absolute difference from 8 neighbours
    padded = np.pad(image, 1, mode="reflect")

    center = padded[1:-1, 1:-1]

    neighbour_differences = []

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):

            if dx == 0 and dy == 0:
                continue

            neighbour = padded[
                1 + dy:1 + dy + image.shape[0],
                1 + dx:1 + dx + image.shape[1]
            ]

            neighbour_differences.append(
                np.abs(center - neighbour)
            )

    neighbourhood_variation = np.mean(
        neighbour_differences,
        axis=0
    )

    return {
        "Local_Std": local_std,
        "Local_Contrast": local_contrast,
        "Gradient_Magnitude": gradient_magnitude,
        "Neighbourhood_Variation": neighbourhood_variation,
    }


# --------------------------------------------------
# Extract statistics for oil and sea separately
# --------------------------------------------------

def calculate_statistics(values):

    return {
        "Mean": float(np.mean(values)),
        "Std": float(np.std(values)),
        "Median": float(np.median(values)),
        "P90": float(np.percentile(values, 90)),
        "P95": float(np.percentile(values, 95)),
        "PixelCount": int(values.size),
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    all_results = []

    print("\nOIL vs SEA TEXTURE ANALYSIS")
    print("=" * 75)

    for image_name in IMAGE_NAMES:

        image_path = os.path.join(
            IMAGE_DIR,
            image_name + ".png"
        )

        mask_path = os.path.join(
            MASK_DIR,
            image_name + "_1D.png"
        )

        if not os.path.exists(image_path):
            print(f"\nMissing image: {image_path}")
            continue

        if not os.path.exists(mask_path):
            print(f"\nMissing mask: {mask_path}")
            continue

        image = np.array(
            Image.open(image_path).convert("L"),
            dtype=np.float32
        )

        mask = np.array(
            Image.open(mask_path)
        )

        if image.shape != mask.shape:
            print(f"\nShape mismatch: {image_name}")
            continue

        # Ground-truth oil pixels are values greater than zero
        oil_pixels = mask > 0
        sea_pixels = mask == 0

        features = calculate_texture_features(image)

        print(f"\nImage: {image_name}")
        print("-" * 75)

        for feature_name, feature_map in features.items():

            oil_values = feature_map[oil_pixels]
            sea_values = feature_map[sea_pixels]

            if oil_values.size == 0 or sea_values.size == 0:
                print(f"Skipping {feature_name}: empty region")
                continue

            oil_stats = calculate_statistics(oil_values)
            sea_stats = calculate_statistics(sea_values)

            print(
                f"{feature_name:27s} "
                f"Oil mean={oil_stats['Mean']:10.3f} "
                f"Sea mean={sea_stats['Mean']:10.3f}"
            )

            all_results.append({
                "Image": image_name,
                "Class": "Oil",
                "Feature": feature_name,
                **oil_stats
            })

            all_results.append({
                "Image": image_name,
                "Class": "Sea",
                "Feature": feature_name,
                **sea_stats
            })

    if not all_results:
        print("\nNo results generated. Check dataset paths.")
        return

    dataframe = pd.DataFrame(all_results)

    dataframe.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETED")
    print(f"Results saved to:\n{OUTPUT_CSV}")
    print("=" * 75)


if __name__ == "__main__":
    main()
