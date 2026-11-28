import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import tifffile


DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "SAR_DATASET_ROOT",
        str(Path.home() / "Desktop" / "SAR_OilSpill_Datasets")
    )
).expanduser().resolve()

DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2]
    / "data" / "manifests" / "master_manifest.csv"
)


DATASET_ADAPTERS = [
    {
        "dataset_name": "sentinel1_part1",
        "category": "oil",
        "image_dir": Path("Part1/images/Oil"),
        "mask_dir": Path("Part1/masks/Mask_oil"),
    },
    {
        "dataset_name": "sentinel1_part2",
        "category": "no_oil",
        "image_dir": Path("Part2/No_Oil_Images/No_oil"),
        "mask_dir": Path("Part2/No_Oil_Masks/Mask_no_oil"),
    },
    {
        "dataset_name": "sentinel1_part2",
        "category": "lookalike",
        "image_dir": Path("Part2/Lookalike_Images/Lookalike"),
        "mask_dir": Path("Part2/Lookalike_Masks/Mask_lookalike"),
    },
]


CSV_FIELDS = [
    "scene_id",
    "dataset_name",
    "category",
    "image_path",
    "mask_path",
    "height",
    "width",
    "channels",
    "image_dtype",
    "mask_dtype",
    "oil_pixels",
    "background_pixels",
    "valid_pixels",
    "oil_percentage",
    "background_percentage",
    "coverage_bin",
    "image_finite",
    "mask_values",
    "quality_status",
    "quality_issues",
    "split",
]


def get_coverage_bin(percentage):
    if percentage is None:
        return "unknown"
    if percentage == 0:
        return "no_oil"
    if percentage < 0.5:
        return "extremely_sparse"
    if percentage < 1:
        return "very_low"
    if percentage < 2:
        return "low"
    if percentage < 5:
        return "moderate"
    if percentage < 10:
        return "high"
    if percentage < 20:
        return "very_high"
    return "dense"


def inspect_scene(image_path, mask_path, dataset_name, category):
    issues = []

    row = {
        "scene_id": f"{dataset_name}_{category}_{image_path.stem}",
        "dataset_name": dataset_name,
        "category": category,
        "image_path": str(image_path.resolve()),
        "mask_path": str(mask_path.resolve()),
        "height": None,
        "width": None,
        "channels": None,
        "image_dtype": None,
        "mask_dtype": None,
        "oil_pixels": None,
        "background_pixels": None,
        "valid_pixels": None,
        "oil_percentage": None,
        "background_percentage": None,
        "coverage_bin": "unknown",
        "image_finite": False,
        "mask_values": "",
        "quality_status": "ERROR",
        "quality_issues": "",
        "split": "",
    }

    try:
        image = tifffile.imread(image_path)
        mask = tifffile.imread(mask_path)

        row["image_dtype"] = str(image.dtype)
        row["mask_dtype"] = str(mask.dtype)

        if image.ndim == 2:
            height, width = image.shape
            channels = 1
            image_valid = np.isfinite(image)

        elif image.ndim == 3:
            height, width, channels = image.shape
            image_valid = np.all(np.isfinite(image), axis=-1)

        else:
            issues.append(
                f"Unsupported image dimensions: {image.shape}"
            )
            height = width = channels = None
            image_valid = None

        if height is not None:
            row["height"] = height
            row["width"] = width
            row["channels"] = channels

        if image_valid is not None:
            row["image_finite"] = bool(np.all(image_valid))

            if not row["image_finite"]:
                issues.append("Image contains non-finite pixels")

        if mask.ndim != 2:
            issues.append(
                f"Mask must be 2D; found shape {mask.shape}"
            )
        elif height is not None and mask.shape != (height, width):
            issues.append(
                f"Image-mask dimension mismatch: "
                f"{(height, width)} vs {mask.shape}"
            )

        unique_values = np.unique(mask)
        row["mask_values"] = ",".join(
            str(value.item()) for value in unique_values
        )

        if not np.all(np.isin(unique_values, [0, 1])):
            issues.append(
                f"Mask contains unexpected values: "
                f"{row['mask_values']}"
            )

        if (
            image_valid is not None
            and mask.ndim == 2
            and mask.shape == image_valid.shape
        ):
            valid_mask = (
                image_valid
                & np.isin(mask, [0, 1])
            )

            valid_pixels = int(np.count_nonzero(valid_mask))
            oil_pixels = int(
                np.count_nonzero((mask == 1) & valid_mask)
            )
            background_pixels = int(
                np.count_nonzero((mask == 0) & valid_mask)
            )

            row["valid_pixels"] = valid_pixels
            row["oil_pixels"] = oil_pixels
            row["background_pixels"] = background_pixels

            if valid_pixels > 0:
                oil_percentage = (
                    oil_pixels / valid_pixels
                ) * 100

                background_percentage = (
                    background_pixels / valid_pixels
                ) * 100

                row["oil_percentage"] = round(
                    oil_percentage, 6
                )
                row["background_percentage"] = round(
                    background_percentage, 6
                )
                row["coverage_bin"] = get_coverage_bin(
                    oil_percentage
                )
            else:
                issues.append("No valid pixels found")

        if issues:
            row["quality_status"] = "ERROR"
        else:
            row["quality_status"] = "PASS"

    except Exception as exc:
        issues.append(
            f"{type(exc).__name__}: {exc}"
        )

    row["quality_issues"] = " | ".join(issues)

    return row


def collect_scenes(data_root):
    for adapter in DATASET_ADAPTERS:
        image_dir = data_root / adapter["image_dir"]
        mask_dir = data_root / adapter["mask_dir"]

        print(f"\nScanning: {adapter['dataset_name']} / "
              f"{adapter['category']}")

        if not image_dir.is_dir():
            print(f"  ERROR: Image directory not found: {image_dir}")
            continue

        if not mask_dir.is_dir():
            print(f"  ERROR: Mask directory not found: {mask_dir}")
            continue

        image_files = sorted(image_dir.glob("*.tif"))
        mask_lookup = {
            path.stem: path
            for path in mask_dir.glob("*.tif")
        }

        print(f"  Images found: {len(image_files)}")
        print(f"  Masks found:  {len(mask_lookup)}")

        for image_path in image_files:
            mask_path = mask_lookup.get(image_path.stem)

            if mask_path is None:
                yield {
                    "scene_id": (
                        f"{adapter['dataset_name']}_"
                        f"{adapter['category']}_"
                        f"{image_path.stem}"
                    ),
                    "dataset_name": adapter["dataset_name"],
                    "category": adapter["category"],
                    "image_path": str(image_path.resolve()),
                    "mask_path": "",
                    "height": None,
                    "width": None,
                    "channels": None,
                    "image_dtype": "",
                    "mask_dtype": "",
                    "oil_pixels": None,
                    "background_pixels": None,
                    "valid_pixels": None,
                    "oil_percentage": None,
                    "background_percentage": None,
                    "coverage_bin": "unknown",
                    "image_finite": False,
                    "mask_values": "",
                    "quality_status": "ERROR",
                    "quality_issues": "Matching mask not found",
                    "split": "",
                }
                continue

            yield inspect_scene(
                image_path,
                mask_path,
                adapter["dataset_name"],
                adapter["category"],
            )

        image_stems = {path.stem for path in image_files}
        extra_masks = set(mask_lookup) - image_stems

        if extra_masks:
            print(
                f"  WARNING: {len(extra_masks)} masks "
                f"have no corresponding image"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Build a master manifest for Sentinel-1 SAR scenes."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Root directory containing Part1 and Part2.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV manifest path.",
    )

    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_path = args.output.resolve()

    if not data_root.is_dir():
        print(f"ERROR: Dataset root does not exist: {data_root}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SENTINEL-1 MASTER DATASET MANIFEST")
    print("=" * 65)
    print(f"Dataset root : {data_root}")
    print(f"Output CSV   : {output_path}")
    print("\nReading TIFF files. This may take some time.")

    total = 0
    passed = 0
    failed = 0
    category_counts = {}

    with output_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_FIELDS,
        )
        writer.writeheader()

        for row in collect_scenes(data_root):
            writer.writerow(row)

            total += 1
            category_counts[row["category"]] = (
                category_counts.get(row["category"], 0) + 1
            )

            if row["quality_status"] == "PASS":
                passed += 1
            else:
                failed += 1

            if total % 50 == 0:
                print(
                    f"Processed {total} scenes | "
                    f"Passed: {passed} | Failed: {failed}"
                )

    print("\n" + "=" * 65)
    print("MANIFEST GENERATION COMPLETE")
    print("=" * 65)
    print(f"Total scenes : {total}")
    print(f"Passed       : {passed}")
    print(f"Failed       : {failed}")

    for category, count in sorted(category_counts.items()):
        print(f"{category:12}: {count}")

    print(f"\nSaved to: {output_path}")

    if failed:
        print(
            "\nWARNING: Some scenes failed validation. "
            "Inspect quality_issues in the CSV."
        )


if __name__ == "__main__":
    main()
