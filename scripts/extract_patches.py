from pathlib import Path

import numpy as np
import rasterio


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_DIR = Path("data/raw/Radar_data/train/images")
MASK_DIR = Path("data/raw/Radar_data/train/masks")

OUTPUT_DIR = Path("data/processed/patches")

PATCH_SIZE = 512


# ============================================================
# SCENE-LEVEL SPLIT
# ============================================================

TRAIN_SCENES = [
    "2018_08_21_.tif",
    "2018_09_14_.tif",
    "2018_12_07.tif",
    "2018_12_19.tif",
    "2018_12_19_b.tif",
    "2018_12_31_b.tif",
    "20190816.tif",
    "20190908.tif",
    "20200307.tif",
    "20200319.tif",
]

VAL_SCENES = [
    "2018_12_07_b.tif",
    "20200224.tif",
    "20200331.tif",
    "20200822.tif",
]


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

TRAIN_IMAGE_DIR = OUTPUT_DIR / "train" / "images"
TRAIN_MASK_DIR = OUTPUT_DIR / "train" / "masks"

VAL_IMAGE_DIR = OUTPUT_DIR / "val" / "images"
VAL_MASK_DIR = OUTPUT_DIR / "val" / "masks"


for directory in [
    TRAIN_IMAGE_DIR,
    TRAIN_MASK_DIR,
    VAL_IMAGE_DIR,
    VAL_MASK_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXTRACT PATCHES FROM ONE SCENE
# ============================================================

def extract_scene(scene_name, split):

    image_path = IMAGE_DIR / scene_name
    mask_path = MASK_DIR / scene_name

    if not image_path.exists():
        print("ERROR: Image not found:", image_path)
        return 0, 0

    if not mask_path.exists():
        print("ERROR: Mask not found:", mask_path)
        return 0, 0

    # --------------------------------------------------------
    # Select output directories
    # --------------------------------------------------------

    if split == "train":

        image_output_dir = TRAIN_IMAGE_DIR
        mask_output_dir = TRAIN_MASK_DIR

    else:

        image_output_dir = VAL_IMAGE_DIR
        mask_output_dir = VAL_MASK_DIR

    # --------------------------------------------------------
    # Read image and mask
    # --------------------------------------------------------

    with rasterio.open(image_path) as image_src:

        image = image_src.read(1)

        image_profile = image_src.profile.copy()

        image_transform = image_src.transform
        image_crs = image_src.crs

    with rasterio.open(mask_path) as mask_src:

        mask = mask_src.read(1)

    # --------------------------------------------------------
    # Check image/mask dimensions
    # --------------------------------------------------------

    if image.shape != mask.shape:

        print()
        print("ERROR: Image/mask size mismatch")
        print("Scene:", scene_name)
        print("Image:", image.shape)
        print("Mask :", mask.shape)

        return 0, 0

    height, width = image.shape

    # --------------------------------------------------------
    # Number of FULL patches only
    # --------------------------------------------------------

    num_rows = height // PATCH_SIZE
    num_cols = width // PATCH_SIZE

    print()
    print("=" * 70)
    print("Scene:", scene_name)
    print("Split:", split)
    print("Image size:", width, "×", height)
    print("Patch grid:", num_rows, "×", num_cols)
    print("Full patches:", num_rows * num_cols)

    patch_count = 0
    oil_patch_count = 0

    # --------------------------------------------------------
    # Extract patches
    # --------------------------------------------------------

    for row in range(num_rows):

        for col in range(num_cols):

            # Pixel coordinates
            y_start = row * PATCH_SIZE
            y_end = y_start + PATCH_SIZE

            x_start = col * PATCH_SIZE
            x_end = x_start + PATCH_SIZE

            # Extract image patch
            image_patch = image[
                y_start:y_end,
                x_start:x_end
            ]

            # Extract mask patch
            mask_patch = mask[
                y_start:y_end,
                x_start:x_end
            ]

            # ------------------------------------------------
            # Safety check
            # ------------------------------------------------

            if image_patch.shape != (
                PATCH_SIZE,
                PATCH_SIZE
            ):
                print(
                    "WARNING: Incorrect image patch shape:",
                    image_patch.shape
                )
                continue

            if mask_patch.shape != (
                PATCH_SIZE,
                PATCH_SIZE
            ):
                print(
                    "WARNING: Incorrect mask patch shape:",
                    mask_patch.shape
                )
                continue

            # ------------------------------------------------
            # Convert mask to binary
            # ------------------------------------------------

            mask_patch = (
                mask_patch > 0
            ).astype(np.uint8)

            # ------------------------------------------------
            # Count oil pixels
            # ------------------------------------------------

            oil_pixels = int(
                np.sum(mask_patch)
            )

            if oil_pixels > 0:
                oil_patch_count += 1

            # ------------------------------------------------
            # Patch filename
            # ------------------------------------------------

            scene_stem = Path(scene_name).stem

            patch_name = (
                f"{scene_stem}"
                f"__r{row:02d}"
                f"_c{col:02d}.tif"
            )

            image_output_path = (
                image_output_dir / patch_name
            )

            mask_output_path = (
                mask_output_dir / patch_name
            )

            # ------------------------------------------------
            # Update raster profile
            # ------------------------------------------------

            patch_profile = image_profile.copy()

            patch_profile.update(
                {
                    "height": PATCH_SIZE,
                    "width": PATCH_SIZE,
                    "count": 1,
                    "dtype": "float32",
                    "transform": rasterio.windows.transform(
                        rasterio.windows.Window(
                            x_start,
                            y_start,
                            PATCH_SIZE,
                            PATCH_SIZE
                        ),
                        image_transform
                    ),
                    "crs": image_crs,
                }
            )

            # ------------------------------------------------
            # Save SAR image patch
            # ------------------------------------------------

            with rasterio.open(
                image_output_path,
                "w",
                **patch_profile
            ) as dst:

                dst.write(
                    image_patch.astype(np.float32),
                    1
                )

            # ------------------------------------------------
            # Save mask patch
            # ------------------------------------------------

            mask_profile = patch_profile.copy()

            mask_profile.update(
                {
                    "dtype": "uint8"
                }
            )

            with rasterio.open(
                mask_output_path,
                "w",
                **mask_profile
            ) as dst:

                dst.write(
                    mask_patch,
                    1
                )

            patch_count += 1

    print("Patches saved:", patch_count)
    print("Oil-containing patches:", oil_patch_count)

    return patch_count, oil_patch_count


# ============================================================
# EXTRACT TRAINING PATCHES
# ============================================================

print()
print("=" * 70)
print("PATCH EXTRACTION")
print("=" * 70)

print()
print("Patch size:", PATCH_SIZE)
print("Output directory:", OUTPUT_DIR)

print()
print("TRAINING PATCH EXTRACTION")
print("=" * 70)

total_train_patches = 0
total_train_oil_patches = 0

for scene in TRAIN_SCENES:

    patches, oil_patches = extract_scene(
        scene,
        "train"
    )

    total_train_patches += patches
    total_train_oil_patches += oil_patches


# ============================================================
# EXTRACT VALIDATION PATCHES
# ============================================================

print()
print()
print("VALIDATION PATCH EXTRACTION")
print("=" * 70)

total_val_patches = 0
total_val_oil_patches = 0

for scene in VAL_SCENES:

    patches, oil_patches = extract_scene(
        scene,
        "val"
    )

    total_val_patches += patches
    total_val_oil_patches += oil_patches


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print()
print("=" * 70)
print("PATCH EXTRACTION COMPLETE")
print("=" * 70)

print()
print("TRAINING")
print("Total patches:", total_train_patches)
print("Oil patches:", total_train_oil_patches)
print(
    "Background patches:",
    total_train_patches - total_train_oil_patches
)

print()
print("VALIDATION")
print("Total patches:", total_val_patches)
print("Oil patches:", total_val_oil_patches)
print(
    "Background patches:",
    total_val_patches - total_val_oil_patches
)

print()
print("Expected:")
print("Training patches: approximately 350")
print("Validation patches: approximately 120")

print()
print("Output:")
print(TRAIN_IMAGE_DIR)
print(TRAIN_MASK_DIR)
print(VAL_IMAGE_DIR)
print(VAL_MASK_DIR)

print()
print("=" * 70)