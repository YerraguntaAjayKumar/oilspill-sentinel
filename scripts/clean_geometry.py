import os
import numpy as np
from PIL import Image
from scipy import ndimage


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

INPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_sar_predictions"
)

OUTPUT_DIR = os.path.join(
    INPUT_DIR,
    "cleaned_geometry"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MIN_AREA = 50


# --------------------------------------------------
# Find prediction masks
# --------------------------------------------------

files = sorted([
    f
    for f in os.listdir(INPUT_DIR)
    if f.endswith("_prediction.png")
])


print("Spill Geometry Cleaning")
print("-----------------------")
print("Images found       :", len(files))
print("Minimum region area:", MIN_AREA, "pixels")


# --------------------------------------------------
# Process each prediction
# --------------------------------------------------

for filename in files:

    input_path = os.path.join(
        INPUT_DIR,
        filename
    )

    output_filename = filename.replace(
        "_prediction.png",
        "_cleaned.png"
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        output_filename
    )

    # Load binary prediction
    prediction = np.array(
        Image.open(input_path)
    )

    binary_mask = prediction > 0

    original_area = int(
        binary_mask.sum()
    )

    # --------------------------------------------------
    # Connected components
    # --------------------------------------------------

    labeled_mask, num_regions = ndimage.label(
        binary_mask
    )

    # Count areas
    region_areas = np.bincount(
        labeled_mask.ravel()
    )

    # Keep regions >= MIN_AREA
    keep_regions = (
        region_areas >= MIN_AREA
    )

    # Region 0 is background
    keep_regions[0] = False

    cleaned_mask = keep_regions[
        labeled_mask
    ]

    cleaned_area = int(
        cleaned_mask.sum()
    )

    removed_area = (
        original_area
        - cleaned_area
    )

    removed_regions = sum(
        region_areas[1:] < MIN_AREA
    )

    kept_regions = sum(
        region_areas[1:] >= MIN_AREA
    )

    # Save as binary PNG
    output_image = (
        cleaned_mask.astype(np.uint8)
        * 255
    )

    Image.fromarray(
        output_image
    ).save(
        output_path
    )

    # --------------------------------------------------
    # Print summary
    # --------------------------------------------------

    print()
    print(filename)
    print("-" * len(filename))

    print(
        "Original regions :",
        num_regions
    )

    print(
        "Regions kept     :",
        kept_regions
    )

    print(
        "Regions removed  :",
        removed_regions
    )

    print(
        "Original area    :",
        original_area,
        "px"
    )

    print(
        "Cleaned area     :",
        cleaned_area,
        "px"
    )

    print(
        "Removed area     :",
        removed_area,
        "px"
    )

    if original_area > 0:
        removed_percentage = (
            removed_area / original_area
        ) * 100
    else:
        removed_percentage = 0

    print(
        "Area removed     :",
        f"{removed_percentage:.2f}%"
    )


print()
print("-----------------------")
print("Geometry cleaning completed.")
print("Output folder:")
print(OUTPUT_DIR)
print("-----------------------")
