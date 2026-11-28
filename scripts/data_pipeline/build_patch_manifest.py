import csv
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUDIT_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "patch_distribution_audit.csv"
)

SCENE_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "scene_split_manifest.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "manifests"
    / "patch_manifest_512_stride256.csv"
)

CONFIGURATION = "512_stride256"
PATCH_SIZE = 512
STRIDE = 256

EXPECTED_PATCH_COUNT = 125804
EXPECTED_SCENE_COUNT = 2567

OUTPUT_COLUMNS = [
    "patch_id",
    "scene_id",
    "category",
    "split",
    "image_path",
    "mask_path",
    "image_height",
    "image_width",
    "patch_index",
    "row",
    "column",
    "patch_size",
    "stride",
    "oil_pixels",
    "background_pixels",
    "total_pixels",
    "oil_percentage",
    "coverage_bin",
]


def read_scene_manifest():
    scenes = {}

    with open(
        SCENE_MANIFEST_PATH,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "scene_id",
            "category",
            "split",
            "image_path",
            "mask_path",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing columns in scene manifest: {sorted(missing)}"
            )

        for record in reader:
            scene_id = record["scene_id"]

            if scene_id in scenes:
                raise ValueError(
                    f"Duplicate scene ID in scene manifest: {scene_id}"
                )

            scenes[scene_id] = record

    return scenes


def main():
    print("=" * 65)
    print("BUILDING PATCH MANIFEST")
    print("=" * 65)

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(AUDIT_PATH)

    if not SCENE_MANIFEST_PATH.exists():
        raise FileNotFoundError(SCENE_MANIFEST_PATH)

    scenes = read_scene_manifest()

    print(f"Scenes in scene manifest: {len(scenes)}")

    output_rows = []

    seen_patch_ids = set()
    seen_coordinates = set()

    category_counts = Counter()
    split_counts = Counter()
    coverage_counts = Counter()
    scene_patch_counts = Counter()

    with open(
        AUDIT_PATH,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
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
            "coverage_bin",
        }

        missing = required_columns - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing audit columns: {sorted(missing)}"
            )

        for record in reader:

            if record["configuration"] != CONFIGURATION:
                continue

            scene_id = record["scene_id"]

            if scene_id not in scenes:
                raise ValueError(
                    f"Patch references unknown scene: {scene_id}"
                )

            scene = scenes[scene_id]

            # Verify category and split inheritance.
            if record["category"] != scene["category"]:
                raise ValueError(
                    f"Category mismatch for {scene_id}"
                )

            if record["split"] != scene["split"]:
                raise ValueError(
                    f"Split mismatch for {scene_id}"
                )

            if record["split"] not in {
                "train",
                "validation",
                "test",
            }:
                raise ValueError(
                    f"Invalid split for {scene_id}: {record['split']}"
                )

            image_height = int(record["image_height"])
            image_width = int(record["image_width"])

            patch_index = int(record["patch_index"])
            row = int(record["row"])
            column = int(record["column"])

            patch_size = int(record["patch_size"])
            stride = int(record["stride"])

            oil_pixels = int(record["oil_pixels"])
            background_pixels = int(record["background_pixels"])
            total_pixels = int(record["total_pixels"])

            oil_percentage = float(record["oil_percentage"])

            # Verify patch configuration.
            if patch_size != PATCH_SIZE:
                raise ValueError("Unexpected patch size")

            if stride != STRIDE:
                raise ValueError("Unexpected stride")

            # Verify patch dimensions and coordinates.
            if total_pixels != PATCH_SIZE * PATCH_SIZE:
                raise ValueError(
                    f"Incorrect patch pixel count: {scene_id}"
                )

            if row < 0 or column < 0:
                raise ValueError(
                    f"Negative patch coordinate: {scene_id}"
                )

            if row + PATCH_SIZE > image_height:
                raise ValueError(
                    f"Patch exceeds image height: {scene_id}"
                )

            if column + PATCH_SIZE > image_width:
                raise ValueError(
                    f"Patch exceeds image width: {scene_id}"
                )

            # Verify pixel accounting.
            if oil_pixels + background_pixels != total_pixels:
                raise ValueError(
                    f"Pixel count mismatch: {scene_id}"
                )

            calculated_percentage = (
                oil_pixels / total_pixels
            ) * 100.0

            if abs(calculated_percentage - oil_percentage) > 0.00001:
                raise ValueError(
                    f"Oil percentage mismatch: {scene_id}"
                )

            # Stable patch identifier.
            patch_id = (
                f"{scene_id}__p{patch_index:05d}"
            )

            if patch_id in seen_patch_ids:
                raise ValueError(
                    f"Duplicate patch ID: {patch_id}"
                )

            coordinate_key = (
                scene_id,
                row,
                column,
            )

            if coordinate_key in seen_coordinates:
                raise ValueError(
                    f"Duplicate patch coordinates: {coordinate_key}"
                )

            seen_patch_ids.add(patch_id)
            seen_coordinates.add(coordinate_key)

            output_rows.append({
                "patch_id": patch_id,
                "scene_id": scene_id,
                "category": record["category"],
                "split": record["split"],
                "image_path": scene["image_path"],
                "mask_path": scene["mask_path"],
                "image_height": image_height,
                "image_width": image_width,
                "patch_index": patch_index,
                "row": row,
                "column": column,
                "patch_size": PATCH_SIZE,
                "stride": STRIDE,
                "oil_pixels": oil_pixels,
                "background_pixels": background_pixels,
                "total_pixels": total_pixels,
                "oil_percentage": oil_percentage,
                "coverage_bin": record["coverage_bin"],
            })

            category_counts[record["category"]] += 1
            split_counts[record["split"]] += 1
            coverage_counts[record["coverage_bin"]] += 1
            scene_patch_counts[scene_id] += 1

    # Final integrity checks.
    if len(output_rows) != EXPECTED_PATCH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PATCH_COUNT} patches, "
            f"found {len(output_rows)}"
        )

    if len(scene_patch_counts) != EXPECTED_SCENE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SCENE_COUNT} scenes, "
            f"found {len(scene_patch_counts)}"
        )

    if len(seen_patch_ids) != len(output_rows):
        raise ValueError("Patch ID uniqueness check failed")

    if len(seen_coordinates) != len(output_rows):
        raise ValueError("Coordinate uniqueness check failed")

    # Write manifest.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_COLUMNS
        )

        writer.writeheader()
        writer.writerows(output_rows)

    # Report.
    print("\nPATCH MANIFEST CREATED")
    print("-" * 65)

    print(f"Configuration       : {CONFIGURATION}")
    print(f"Patch size          : {PATCH_SIZE} x {PATCH_SIZE}")
    print(f"Stride              : {STRIDE}")
    print(f"Total patches       : {len(output_rows)}")
    print(f"Scenes represented  : {len(scene_patch_counts)}")

    print("\nCATEGORY DISTRIBUTION")

    for category, count in sorted(category_counts.items()):
        print(f"{category:15}: {count:>10,}")

    print("\nSPLIT DISTRIBUTION")

    for split in ["train", "validation", "test"]:
        print(f"{split:15}: {split_counts[split]:>10,}")

    print("\nCOVERAGE DISTRIBUTION")

    for coverage, count in sorted(coverage_counts.items()):
        print(f"{coverage:15}: {count:>10,}")

    print("\nINTEGRITY CHECKS")
    print("-" * 65)
    print("Unique patch IDs        : PASSED")
    print("Unique scene coordinates: PASSED")
    print("Patch boundaries        : PASSED")
    print("Pixel accounting        : PASSED")
    print("Category inheritance    : PASSED")
    print("Split inheritance       : PASSED")
    print("Expected patch count    : PASSED")
    print("Expected scene count    : PASSED")

    print("\nOUTPUT")
    print(OUTPUT_PATH)

    print("\nNo image or mask files were copied or modified.")


if __name__ == "__main__":
    main()