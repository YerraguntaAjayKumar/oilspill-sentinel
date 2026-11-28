import csv
import sys

from pathlib import Path
from collections import Counter

import numpy as np
import tifffile


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "scene_split_manifest.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "manifests"
)

PATCH_CONFIGURATIONS = [
    {"name": "256_stride256", "patch_size": 256, "stride": 256},
    {"name": "256_stride128", "patch_size": 256, "stride": 128},
    {"name": "512_stride512", "patch_size": 512, "stride": 512},
    {"name": "512_stride256", "patch_size": 512, "stride": 256},
]

EXPECTED_SCENES = 2567
EXPECTED_EXCLUDED_SCENES = 3

EXPECTED_CATEGORIES = {
    "oil",
    "no_oil",
    "lookalike"
}

EXPECTED_SPLITS = {
    "train",
    "validation",
    "test"
}

ALLOWED_SPLITS = EXPECTED_SPLITS | {"excluded"}


# ============================================================
# COVERAGE CLASSIFICATION
# ============================================================

def classify_coverage(oil_percentage):

    if oil_percentage == 0:
        return "empty"

    elif oil_percentage <= 0.1:
        return "trace"

    elif oil_percentage <= 0.5:
        return "very_low"

    elif oil_percentage <= 1.0:
        return "low"

    elif oil_percentage <= 5.0:
        return "moderate"

    elif oil_percentage <= 20.0:
        return "high"

    else:
        return "very_high"


# ============================================================
# LOAD SCENE MANIFEST
# ============================================================

def load_scenes():

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    all_scenes = []

    with open(
        MANIFEST_PATH,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "scene_id",
            "category",
            "split",
            "mask_path"
        }

        actual_columns = set(reader.fieldnames or [])

        missing = required_columns - actual_columns

        if missing:

            raise ValueError(
                f"Missing manifest columns: {missing}"
            )

        for row in reader:

            all_scenes.append(row)

    # --------------------------------------------------------
    # Validate unique scene IDs across the complete manifest.
    # --------------------------------------------------------

    scene_ids = [
        scene["scene_id"] for scene in all_scenes
    ]

    if len(scene_ids) != len(set(scene_ids)):

        raise ValueError(
            "Duplicate scene IDs found."
        )

    # --------------------------------------------------------
    # Validate categories and split assignments.
    # This includes excluded scenes.
    # --------------------------------------------------------

    for scene in all_scenes:

        category = scene["category"].strip().lower()

        split = scene["split"].strip().lower()

        if category not in EXPECTED_CATEGORIES:

            raise ValueError(
                f"Unexpected category: {category}"
            )

        if split not in ALLOWED_SPLITS:

            raise ValueError(
                f"Unexpected split: {split}"
            )

    # --------------------------------------------------------
    # Separate eligible and excluded scenes.
    # --------------------------------------------------------

    excluded_scenes = [
        scene for scene in all_scenes
        if scene["split"].strip().lower() == "excluded"
    ]

    scenes = [
        scene for scene in all_scenes
        if scene["split"].strip().lower() in EXPECTED_SPLITS
    ]

    # --------------------------------------------------------
    # Verify expected counts.
    # --------------------------------------------------------

    if len(scenes) != EXPECTED_SCENES:

        raise ValueError(
            f"Expected {EXPECTED_SCENES} eligible scenes, "
            f"found {len(scenes)}"
        )

    if len(excluded_scenes) != EXPECTED_EXCLUDED_SCENES:

        raise ValueError(
            f"Expected {EXPECTED_EXCLUDED_SCENES} excluded scenes, "
            f"found {len(excluded_scenes)}"
        )

    print("\nMANIFEST VALIDATION")
    print("-" * 60)

    print(f"Total manifest records : {len(all_scenes)}")
    print(f"Eligible scenes        : {len(scenes)}")
    print(f"Excluded scenes        : {len(excluded_scenes)}")

    print("\nEligible split counts:")

    split_counts = Counter(
        scene["split"].strip().lower()
        for scene in scenes
    )

    for split in ["train", "validation", "test"]:

        print(f"{split:15}: {split_counts[split]:,}")

    print("\nEligible category counts:")

    category_counts = Counter(
        scene["category"].strip().lower()
        for scene in scenes
    )

    for category in sorted(EXPECTED_CATEGORIES):

        print(f"{category:15}: {category_counts[category]:,}")

    return scenes


# ============================================================
# GENERATE PATCH START POSITIONS
# ============================================================

def generate_positions(length, patch_size, stride):

    if length < patch_size:

        raise ValueError(
            f"Dimension {length} is smaller than "
            f"patch size {patch_size}"
        )

    positions = list(
        range(0, length - patch_size + 1, stride)
    )

    final_position = length - patch_size

    # Anchor the final patch to the image boundary.
    # This ensures right/bottom edges are not discarded.

    if positions[-1] != final_position:

        positions.append(final_position)

    return positions


# ============================================================
# BUILD INTEGRAL IMAGE
# ============================================================

def build_integral_image(mask):

    # Integral image allows rapid calculation of
    # oil-pixel counts inside rectangular patches.

    integral = np.zeros(
        (mask.shape[0] + 1, mask.shape[1] + 1),
        dtype=np.int64
    )

    integral[1:, 1:] = (
        mask.astype(np.int64)
        .cumsum(axis=0)
        .cumsum(axis=1)
    )

    return integral


# ============================================================
# COUNT OIL PIXELS IN ALL PATCHES
# ============================================================

def calculate_patch_counts(
    integral,
    y_positions,
    x_positions,
    patch_size
):

    y1 = np.asarray(y_positions)

    x1 = np.asarray(x_positions)

    y2 = y1 + patch_size

    x2 = x1 + patch_size

    counts = (
        integral[y2[:, None], x2[None, :]]
        - integral[y1[:, None], x2[None, :]]
        - integral[y2[:, None], x1[None, :]]
        + integral[y1[:, None], x1[None, :]]
    )

    return counts


# ============================================================
# OUTPUT CONFIGURATION
# ============================================================

PATCH_FIELDS = [
    "configuration",
    "patch_size",
    "stride",
    "scene_id",
    "category",
    "split",
    "image_height",
    "image_width",
    "patch_index",
    "row",
    "column",
    "oil_pixels",
    "background_pixels",
    "total_pixels",
    "oil_percentage",
    "coverage_bin"
]


SUMMARY_FIELDS = [
    "configuration",
    "patch_size",
    "stride",
    "split",
    "category",
    "coverage_bin",
    "patch_count"
]


SCENE_FIELDS = [
    "configuration",
    "patch_size",
    "stride",
    "scene_id",
    "category",
    "split",
    "total_patches",
    "oil_patches",
    "empty_patches",
    "total_oil_pixels_across_patches",
    "maximum_patch_oil_percentage"
]


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    print("=" * 70)
    print("PATCH DISTRIBUTION AUDIT")
    print("=" * 70)

    # Load only eligible scenes.
    # The three excluded records are not processed.

    scenes = load_scenes()

    print(f"\nScenes loaded for patch audit: {len(scenes)}")

    print("\nPatch configurations:")

    for config in PATCH_CONFIGURATIONS:

        print(
            f"  {config['name']}: "
            f"{config['patch_size']}x"
            f"{config['patch_size']}, "
            f"stride={config['stride']}"
        )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    patch_path = (
        OUTPUT_DIRECTORY
        / "patch_distribution_audit.csv"
    )

    summary_path = (
        OUTPUT_DIRECTORY
        / "patch_distribution_summary.csv"
    )

    scene_path = (
        OUTPUT_DIRECTORY
        / "patch_distribution_by_scene.csv"
    )

    # Temporary file prevents a failed run from
    # replacing a previously completed audit.

    temp_patch_path = patch_path.with_suffix(".csv.tmp")

    summary_counts = Counter()

    scene_summaries = []

    total_patches = Counter()

    # ========================================================
    # OPEN PATCH INVENTORY
    # ========================================================

    with open(
        temp_patch_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as patch_file:

        patch_writer = csv.DictWriter(
            patch_file,
            fieldnames=PATCH_FIELDS
        )

        patch_writer.writeheader()

        # ====================================================
        # PROCESS EACH SCENE
        # ====================================================

        for scene_index, scene in enumerate(
            scenes,
            start=1
        ):

            scene_id = scene["scene_id"]

            category = scene["category"].strip().lower()

            split = scene["split"].strip().lower()

            mask_path = Path(scene["mask_path"])

            if not mask_path.exists():

                raise FileNotFoundError(
                    f"Mask missing for {scene_id}: {mask_path}"
                )

            print(
                f"\rProcessing scene "
                f"{scene_index}/{len(scenes)}: {scene_id}",
                end="",
                flush=True
            )

            # Read mask only.
            # SAR image files are not loaded.

            mask = tifffile.imread(mask_path)

            if mask.ndim != 2:

                raise ValueError(
                    f"Expected 2D mask for {scene_id}, "
                    f"found shape {mask.shape}"
                )

            height, width = mask.shape

            # Ensure masks contain only binary values.

            unique_values = np.unique(mask)

            if not np.isin(unique_values, [0, 1]).all():

                raise ValueError(
                    f"Non-binary mask detected in {scene_id}: "
                    f"{unique_values}"
                )

            # Cross-check dimensions against manifest.

            if "height" in scene and scene["height"]:

                if int(scene["height"]) != height:

                    raise ValueError(
                        f"Height mismatch for {scene_id}"
                    )

            if "width" in scene and scene["width"]:

                if int(scene["width"]) != width:

                    raise ValueError(
                        f"Width mismatch for {scene_id}"
                    )

            integral = build_integral_image(mask)

            # ================================================
            # PROCESS ALL CONFIGURATIONS
            # ================================================

            for config in PATCH_CONFIGURATIONS:

                config_name = config["name"]

                patch_size = config["patch_size"]

                stride = config["stride"]

                y_positions = generate_positions(
                    height,
                    patch_size,
                    stride
                )

                x_positions = generate_positions(
                    width,
                    patch_size,
                    stride
                )

                counts = calculate_patch_counts(
                    integral,
                    y_positions,
                    x_positions,
                    patch_size
                )

                total_pixels = patch_size * patch_size

                scene_patch_count = 0

                scene_oil_patches = 0

                scene_empty_patches = 0

                scene_total_oil_pixels = 0

                scene_max_coverage = 0.0

                for row_index, y in enumerate(y_positions):

                    for col_index, x in enumerate(x_positions):

                        oil_pixels = int(
                            counts[row_index, col_index]
                        )

                        background_pixels = (
                            total_pixels - oil_pixels
                        )

                        oil_percentage = (
                            oil_pixels / total_pixels
                        ) * 100.0

                        coverage_bin = classify_coverage(
                            oil_percentage
                        )

                        patch_index = (
                            row_index * len(x_positions)
                            + col_index
                        )

                        patch_writer.writerow({

                            "configuration": config_name,

                            "patch_size": patch_size,

                            "stride": stride,

                            "scene_id": scene_id,

                            "category": category,

                            "split": split,

                            "image_height": height,

                            "image_width": width,

                            "patch_index": patch_index,

                            "row": y,

                            "column": x,

                            "oil_pixels": oil_pixels,

                            "background_pixels": background_pixels,

                            "total_pixels": total_pixels,

                            "oil_percentage": round(
                                oil_percentage,
                                8
                            ),

                            "coverage_bin": coverage_bin
                        })

                        summary_counts[
                            (
                                config_name,
                                patch_size,
                                stride,
                                split,
                                category,
                                coverage_bin
                            )
                        ] += 1

                        scene_patch_count += 1

                        scene_total_oil_pixels += oil_pixels

                        if oil_pixels > 0:

                            scene_oil_patches += 1

                        else:

                            scene_empty_patches += 1

                        scene_max_coverage = max(
                            scene_max_coverage,
                            oil_percentage
                        )

                # ============================================
                # SAVE PER-SCENE STATISTICS
                # ============================================

                scene_summaries.append({

                    "configuration": config_name,

                    "patch_size": patch_size,

                    "stride": stride,

                    "scene_id": scene_id,

                    "category": category,

                    "split": split,

                    "total_patches": scene_patch_count,

                    "oil_patches": scene_oil_patches,

                    "empty_patches": scene_empty_patches,

                    "total_oil_pixels_across_patches":
                        scene_total_oil_pixels,

                    "maximum_patch_oil_percentage":
                        round(scene_max_coverage, 8)
                })

                total_patches[config_name] += scene_patch_count

            # Release memory before processing the next scene.

            del mask
            del integral

    # ========================================================
    # COMMIT PATCH INVENTORY
    # ========================================================

    temp_patch_path.replace(patch_path)

    # ========================================================
    # WRITE SUMMARY CSV
    # ========================================================

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=SUMMARY_FIELDS
        )

        writer.writeheader()

        for key, count in sorted(summary_counts.items()):

            config, size, stride, split, category, coverage = key

            writer.writerow({

                "configuration": config,

                "patch_size": size,

                "stride": stride,

                "split": split,

                "category": category,

                "coverage_bin": coverage,

                "patch_count": count
            })

    # ========================================================
    # WRITE PER-SCENE SUMMARY
    # ========================================================

    with open(
        scene_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=SCENE_FIELDS
        )

        writer.writeheader()

        writer.writerows(scene_summaries)

    # ========================================================
    # DISPLAY SUMMARY
    # ========================================================

    print("\n")

    print("=" * 70)
    print("PATCH AUDIT COMPLETED")
    print("=" * 70)

    print(f"\nScenes processed: {len(scenes):,}")

    for config in PATCH_CONFIGURATIONS:

        name = config["name"]

        print(
            f"\n{name}: "
            f"{total_patches[name]:,} patches"
        )

    print("\nGenerated files:")

    print(patch_path)

    print(summary_path)

    print(scene_path)

    print("\nPATCH DISTRIBUTION AUDIT SUCCESSFUL")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            f"\nERROR: {error}",
            file=sys.stderr
        )

        sys.exit(1)