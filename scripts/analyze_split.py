from pathlib import Path
import rasterio
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

IMAGE_DIR = Path("data/raw/Radar_data/train/images")
MASK_DIR = Path("data/raw/Radar_data/train/masks")

PATCH_SIZE = 512


# ============================================================
# SCENE LIST
# ============================================================

SCENES = [
    "2018_08_21_.tif",
    "2018_09_14_.tif",
    "2018_12_07.tif",
    "2018_12_07_b.tif",
    "2018_12_19.tif",
    "2018_12_19_b.tif",
    "2018_12_31_b.tif",
    "20190816.tif",
    "20190908.tif",
    "20200224.tif",
    "20200307.tif",
    "20200319.tif",
    "20200331.tif",
    "20200822.tif",
]


# ============================================================
# CALCULATE PATCH STATISTICS FOR ONE SCENE
# ============================================================

def analyze_scene(filename):

    image_path = IMAGE_DIR / filename
    mask_path = MASK_DIR / filename

    with rasterio.open(image_path) as src:
        image = src.read(1)

    with rasterio.open(mask_path) as src:
        mask = src.read(1)

    height, width = image.shape

    num_rows = height // PATCH_SIZE
    num_cols = width // PATCH_SIZE

    total_patches = 0
    oil_patches = 0
    background_patches = 0

    oil_percentages = []

    for row in range(num_rows):

        for col in range(num_cols):

            y_start = row * PATCH_SIZE
            y_end = y_start + PATCH_SIZE

            x_start = col * PATCH_SIZE
            x_end = x_start + PATCH_SIZE

            mask_patch = mask[y_start:y_end, x_start:x_end]

            oil_pixels = np.sum(mask_patch > 0)

            total_pixels = mask_patch.size

            oil_percentage = (
                oil_pixels / total_pixels
            ) * 100

            oil_percentages.append(oil_percentage)

            total_patches += 1

            if oil_pixels > 0:
                oil_patches += 1
            else:
                background_patches += 1

    return {
        "filename": filename,
        "total_patches": total_patches,
        "oil_patches": oil_patches,
        "background_patches": background_patches,
        "oil_patch_percentage": (
            oil_patches / total_patches
        ) * 100,
        "mean_patch_oil_percentage": np.mean(
            oil_percentages
        ),
    }


# ============================================================
# ANALYZE ALL SCENES
# ============================================================

scene_stats = {}

for filename in SCENES:

    scene_stats[filename] = analyze_scene(filename)


# ============================================================
# PRINT INDIVIDUAL SCENE STATISTICS
# ============================================================

print()
print("=" * 100)
print("SCENE PATCH STATISTICS")
print("=" * 100)

print()

for filename in SCENES:

    s = scene_stats[filename]

    print(
        f"{filename:<25}"
        f"Total={s['total_patches']:<4} "
        f"Oil={s['oil_patches']:<3} "
        f"Background={s['background_patches']:<3} "
        f"OilPatch%={s['oil_patch_percentage']:.2f}%"
    )


# ============================================================
# CANDIDATE SPLITS
# ============================================================

splits = {

    "SPLIT A": [
        "2018_08_21_.tif",
        "2018_09_14_.tif",
        "2018_12_07.tif",
        "2018_12_19.tif",
        "2018_12_19_b.tif",
        "2018_12_31_b.tif",
        "20190816.tif",
        "20190908.tif",
        "20200224.tif",
        "20200307.tif",
    ],

    "SPLIT B": [
        "2018_08_21_.tif",
        "2018_09_14_.tif",
        "2018_12_07.tif",
        "2018_12_07_b.tif",
        "2018_12_19.tif",
        "2018_12_19_b.tif",
        "2018_12_31_b.tif",
        "20190816.tif",
        "20200224.tif",
        "20200307.tif",
    ],

    "SPLIT C": [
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
    ],
}


# ============================================================
# VALIDATION SCENES
# ============================================================

all_scenes = set(SCENES)


# ============================================================
# FUNCTION TO SUM SPLIT STATISTICS
# ============================================================

def summarize_split(scene_names):

    total_patches = 0
    oil_patches = 0
    background_patches = 0

    for filename in scene_names:

        s = scene_stats[filename]

        total_patches += s["total_patches"]
        oil_patches += s["oil_patches"]
        background_patches += s["background_patches"]

    oil_patch_percentage = (
        oil_patches / total_patches
    ) * 100

    return {
        "scenes": len(scene_names),
        "total_patches": total_patches,
        "oil_patches": oil_patches,
        "background_patches": background_patches,
        "oil_patch_percentage": oil_patch_percentage,
    }


# ============================================================
# PRINT CANDIDATE SPLITS
# ============================================================

print()
print("=" * 100)
print("CANDIDATE TRAIN / VALIDATION SPLITS")
print("=" * 100)


for split_name, train_scenes in splits.items():

    validation_scenes = sorted(
        all_scenes - set(train_scenes)
    )

    train = summarize_split(train_scenes)
    validation = summarize_split(validation_scenes)

    print()
    print("-" * 100)
    print(split_name)
    print("-" * 100)

    print()
    print("TRAINING")
    print("Scenes:", train["scenes"])
    print("Total patches:", train["total_patches"])
    print("Oil patches:", train["oil_patches"])
    print("Background patches:", train["background_patches"])
    print(
        "Oil-containing patch percentage:",
        f"{train['oil_patch_percentage']:.2f}%"
    )

    print()
    print("VALIDATION")
    print("Scenes:", validation["scenes"])
    print("Total patches:", validation["total_patches"])
    print("Oil patches:", validation["oil_patches"])
    print("Background patches:", validation["background_patches"])
    print(
        "Oil-containing patch percentage:",
        f"{validation['oil_patch_percentage']:.2f}%"
    )

    print()
    print("Validation scenes:")

    for scene in validation_scenes:
        print("  -", scene)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 100)
print("SPLIT ANALYSIS COMPLETE")
print("=" * 100)