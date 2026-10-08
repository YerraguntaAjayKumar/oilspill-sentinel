import rasterio
import numpy as np
from pathlib import Path


# --------------------------------------------------
# Paths
# --------------------------------------------------

image_path = Path(
    "data/raw/Radar_data/train/images/2018_08_21_.tif"
)

mask_path = Path(
    "data/raw/Radar_data/train/masks/2018_08_21_.tif"
)


# --------------------------------------------------
# Read satellite image
# --------------------------------------------------

with rasterio.open(image_path) as src:

    image = src.read()

    print("========== SATELLITE IMAGE ==========")

    print("File:", image_path.name)
    print("Width:", src.width)
    print("Height:", src.height)
    print("Number of bands:", src.count)
    print("Data type:", src.dtypes)
    print("CRS:", src.crs)

    print()
    print("Image array shape:", image.shape)

    for i in range(src.count):

        band = image[i]

        print()
        print(f"Band {i + 1}")
        print("Min:", np.min(band))
        print("Max:", np.max(band))
        print("Mean:", np.mean(band))
        print("Std:", np.std(band))


# --------------------------------------------------
# Read mask
# --------------------------------------------------

with rasterio.open(mask_path) as src:

    mask = src.read()

    print()
    print("========== MASK ==========")

    print("File:", mask_path.name)
    print("Width:", src.width)
    print("Height:", src.height)
    print("Number of bands:", src.count)
    print("Data type:", src.dtypes)

    print()
    print("Mask array shape:", mask.shape)

    unique_values, counts = np.unique(
        mask,
        return_counts=True
    )

    print("Unique values:", unique_values)

    print()
    print("Pixel counts:")

    for value, count in zip(unique_values, counts):

        print(
            f"Value {value}: {count} pixels"
        )