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

PREDICTION_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_sar_predictions"
)


# --------------------------------------------------
# Find prediction masks
# --------------------------------------------------

files = sorted([
    f
    for f in os.listdir(PREDICTION_DIR)
    if f.endswith("_prediction.png")
])


print("Detailed Spill Geometry Analysis")
print("---------------------------------")
print("Prediction images found:", len(files))


# --------------------------------------------------
# Analyze each image
# --------------------------------------------------

for filename in files:

    prediction_path = os.path.join(
        PREDICTION_DIR,
        filename
    )

    prediction = np.array(
        Image.open(prediction_path)
    )

    binary_mask = prediction > 0

    height, width = binary_mask.shape

    # --------------------------------------------------
    # Connected components
    # --------------------------------------------------

    labeled_mask, num_regions = ndimage.label(
        binary_mask
    )

    objects = ndimage.find_objects(
        labeled_mask
    )

    regions = []

    for region_id, slice_obj in enumerate(
        objects,
        start=1
    ):

        if slice_obj is None:
            continue

        region_mask = (
            labeled_mask[slice_obj]
            == region_id
        )

        area = int(region_mask.sum())

        # Coordinates inside region
        rows, cols = np.where(region_mask)

        min_row = int(
            rows.min() + slice_obj[0].start
        )

        max_row = int(
            rows.max() + slice_obj[0].start
        )

        min_col = int(
            cols.min() + slice_obj[1].start
        )

        max_col = int(
            cols.max() + slice_obj[1].start
        )

        region_height = max_row - min_row + 1
        region_width = max_col - min_col + 1

        aspect_ratio = (
            region_width / region_height
            if region_height > 0
            else 0
        )

        centroid_row = float(
            rows.mean() + slice_obj[0].start
        )

        centroid_col = float(
            cols.mean() + slice_obj[1].start
        )

        # --------------------------------------------------
        # Perimeter
        # --------------------------------------------------

        full_region = np.zeros(
            (height, width),
            dtype=bool
        )

        full_region[slice_obj] = region_mask

        eroded = ndimage.binary_erosion(
            full_region
        )

        boundary = full_region & ~eroded

        perimeter = int(boundary.sum())

        # --------------------------------------------------
        # Compactness
        #
        # Formula:
        # 4 * pi * Area / Perimeter^2
        #
        # Higher value = more compact
        # Lower value = more irregular or elongated
        # --------------------------------------------------

        if perimeter > 0:
            compactness = (
                4 * np.pi * area
            ) / (perimeter ** 2)
        else:
            compactness = 0

        # --------------------------------------------------
        # Boundary touching
        # --------------------------------------------------

        touches_top = min_row == 0
        touches_bottom = max_row == height - 1
        touches_left = min_col == 0
        touches_right = max_col == width - 1

        touches_boundary = (
            touches_top
            or touches_bottom
            or touches_left
            or touches_right
        )

        regions.append({
            "area": area,
            "bbox": (
                min_row,
                min_col,
                max_row,
                max_col
            ),
            "width": region_width,
            "height": region_height,
            "aspect_ratio": aspect_ratio,
            "perimeter": perimeter,
            "compactness": compactness,
            "centroid": (
                centroid_row,
                centroid_col
            ),
            "touches_boundary": touches_boundary
        })


    # --------------------------------------------------
    # Sort largest first
    # --------------------------------------------------

    regions.sort(
        key=lambda x: x["area"],
        reverse=True
    )


    # --------------------------------------------------
    # Image summary
    # --------------------------------------------------

    total_area = int(
        binary_mask.sum()
    )

    coverage = (
        total_area / (height * width)
    ) * 100


    print()
    print(filename)
    print("-" * len(filename))

    print(
        "Image size             :",
        f"{width} x {height}"
    )

    print(
        "Total predicted pixels :",
        total_area
    )

    print(
        "Image coverage         :",
        f"{coverage:.2f}%"
    )

    print(
        "Connected regions      :",
        num_regions
    )


    # --------------------------------------------------
    # Region details
    # --------------------------------------------------

    print()
    print("Regions:")

    for i, region in enumerate(
        regions,
        start=1
    ):

        print()
        print(
            f"  Region {i}"
        )

        print(
            f"    Area          : {region['area']} px"
        )

        print(
            f"    Width         : {region['width']} px"
        )

        print(
            f"    Height        : {region['height']} px"
        )

        print(
            f"    Aspect ratio  : {region['aspect_ratio']:.3f}"
        )

        print(
            f"    Perimeter     : {region['perimeter']} px"
        )

        print(
            f"    Compactness   : {region['compactness']:.3f}"
        )

        print(
            f"    Centroid      : {region['centroid']}"
        )

        print(
            f"    BBox          : {region['bbox']}"
        )

        print(
            f"    Touches edge  : {region['touches_boundary']}"
        )


print()
print("---------------------------------")
print("Detailed geometry analysis completed.")
print("---------------------------------")
