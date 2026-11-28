import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import tifffile


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST = (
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

EXPECTED_TRAIN_SCENES = 1796

EXPECTED_CHANNELS = 2

DEFAULT_CHUNK_ROWS = 256


# ============================================================
# ONLINE STATISTICS
# ============================================================

class RunningStatistics:
    """
    Calculates mean and population standard deviation
    incrementally without loading the complete dataset.
    """

    def __init__(self):

        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

        self.minimum = float("inf")
        self.maximum = float("-inf")

    def update(self, values):

        if len(values) == 0:
            return

        batch_count = len(values)

        batch_mean = float(
            np.mean(values, dtype=np.float64)
        )

        batch_variance = float(
            np.var(values, dtype=np.float64)
        )

        batch_m2 = batch_variance * batch_count

        batch_min = float(np.min(values))
        batch_max = float(np.max(values))

        if self.count == 0:

            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2

        else:

            combined_count = self.count + batch_count

            delta = batch_mean - self.mean

            self.m2 += (
                batch_m2
                + delta * delta
                * self.count
                * batch_count
                / combined_count
            )

            self.mean += (
                delta * batch_count / combined_count
            )

            self.count = combined_count

        self.minimum = min(self.minimum, batch_min)
        self.maximum = max(self.maximum, batch_max)

    def result(self):

        if self.count == 0:

            raise ValueError(
                "No valid pixels were found."
            )

        variance = self.m2 / self.count

        std = np.sqrt(max(variance, 0.0))

        return {
            "valid_pixel_count": self.count,
            "mean": self.mean,
            "standard_deviation": float(std),
            "minimum": self.minimum,
            "maximum": self.maximum
        }


# ============================================================
# LOAD TRAINING SCENES
# ============================================================

def load_training_scenes(manifest_path):

    if not manifest_path.exists():

        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    training_scenes = []

    with open(
        manifest_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "scene_id",
            "image_path",
            "split"
        }

        actual_columns = set(reader.fieldnames or [])

        missing = required_columns - actual_columns

        if missing:

            raise ValueError(
                f"Missing manifest columns: {missing}"
            )

        for row in reader:

            if row["split"].strip().lower() == "train":

                training_scenes.append(row)

    if not training_scenes:

        raise ValueError(
            "No training scenes found in manifest."
        )

    scene_ids = [
        row["scene_id"] for row in training_scenes
    ]

    if len(scene_ids) != len(set(scene_ids)):

        raise ValueError(
            "Duplicate scene IDs found in training split."
        )

    if len(training_scenes) != EXPECTED_TRAIN_SCENES:

        raise ValueError(
            f"Expected {EXPECTED_TRAIN_SCENES} training scenes, "
            f"but found {len(training_scenes)}. "
            "Check the scene split manifest before continuing."
        )

    return training_scenes


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(
    image_path,
    channel_statistics,
    chunk_rows
):

    image = tifffile.imread(image_path)

    if image.ndim != 3:

        raise ValueError(
            f"Unexpected image dimensions: {image.shape}"
        )

    if image.shape[2] != EXPECTED_CHANNELS:

        raise ValueError(
            f"Expected {EXPECTED_CHANNELS} channels, "
            f"found {image.shape[2]} in {image_path}"
        )

    height = image.shape[0]

    valid_pixels_total = 0

    for start_row in range(0, height, chunk_rows):

        end_row = min(
            start_row + chunk_rows,
            height
        )

        chunk = image[start_row:end_row]

        # A pixel is valid only when both channels
        # contain finite values.

        valid_mask = np.isfinite(chunk).all(axis=2)

        valid_count = int(np.count_nonzero(valid_mask))

        valid_pixels_total += valid_count

        if valid_count == 0:
            continue

        for channel in range(EXPECTED_CHANNELS):

            values = chunk[:, :, channel][valid_mask]

            values = values.astype(
                np.float64,
                copy=False
            )

            channel_statistics[channel].update(values)

    return valid_pixels_total


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Calculate channel-wise normalization statistics "
            "using training scenes only."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIRECTORY
    )

    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=DEFAULT_CHUNK_ROWS
    )

    args = parser.parse_args()

    if args.chunk_rows <= 0:

        raise ValueError(
            "Chunk rows must be greater than zero."
        )

    print("=" * 65)
    print("TRAINING DATA NORMALIZATION STATISTICS")
    print("=" * 65)

    print("\nLoading scene split manifest...")

    training_scenes = load_training_scenes(
        args.manifest
    )

    print(
        f"Training scenes found: {len(training_scenes)}"
    )

    print(
        f"Chunk size: {args.chunk_rows} rows"
    )

    channel_statistics = [
        RunningStatistics(),
        RunningStatistics()
    ]

    processed_scenes = 0

    total_valid_pixels = 0

    print("\nProcessing training images...\n")

    for index, scene in enumerate(
        training_scenes,
        start=1
    ):

        scene_id = scene["scene_id"]

        image_path = Path(scene["image_path"])

        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found for scene {scene_id}: "
                f"{image_path}"
            )

        valid_pixels = process_image(
            image_path,
            channel_statistics,
            args.chunk_rows
        )

        processed_scenes += 1

        total_valid_pixels += valid_pixels

        if index % 25 == 0 or index == len(training_scenes):

            print(
                f"Processed {index:4d}/"
                f"{len(training_scenes)} scenes"
            )

    # ========================================================
    # COLLECT RESULTS
    # ========================================================

    results = {}

    for channel in range(EXPECTED_CHANNELS):

        results[f"channel_{channel}"] = (
            channel_statistics[channel].result()
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = (
        args.output_dir
        / "normalization_stats_train.json"
    )

    csv_path = (
        args.output_dir
        / "normalization_stats_train.csv"
    )

    output = {
        "dataset": "Sentinel-1 Parts I and II",
        "split": "train",
        "training_scenes": processed_scenes,
        "total_valid_pixels": total_valid_pixels,
        "channels": EXPECTED_CHANNELS,
        "chunk_rows": args.chunk_rows,
        "standard_deviation_type": "population",
        "invalid_pixel_policy": (
            "A pixel is excluded if either channel is non-finite."
        ),
        "channel_order": {
            "channel_0": "VH (provisional)",
            "channel_1": "VV (provisional)"
        },
        "normalization": results
    }

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4
        )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "channel",
            "provisional_polarization",
            "valid_pixel_count",
            "mean",
            "standard_deviation",
            "minimum",
            "maximum"
        ])

        for channel in range(EXPECTED_CHANNELS):

            stats = results[f"channel_{channel}"]

            polarization = (
                "VH (provisional)"
                if channel == 0
                else "VV (provisional)"
            )

            writer.writerow([
                channel,
                polarization,
                stats["valid_pixel_count"],
                stats["mean"],
                stats["standard_deviation"],
                stats["minimum"],
                stats["maximum"]
            ])

    # ========================================================
    # DISPLAY RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("NORMALIZATION RESULTS")
    print("=" * 65)

    for channel in range(EXPECTED_CHANNELS):

        stats = results[f"channel_{channel}"]

        print(f"\nChannel {channel}")

        print(
            f"  Mean:  {stats['mean']:.8f}"
        )

        print(
            f"  Std:   {stats['standard_deviation']:.8f}"
        )

        print(
            f"  Min:   {stats['minimum']:.8f}"
        )

        print(
            f"  Max:   {stats['maximum']:.8f}"
        )

        print(
            f"  Valid pixels: {stats['valid_pixel_count']:,}"
        )

    print("\n" + "=" * 65)

    print(
        f"Processed scenes: {processed_scenes}"
    )

    print(
        f"Total valid pixels: {total_valid_pixels:,}"
    )

    print("\nSaved results:")

    print(json_path)
    print(csv_path)

    print("\nNORMALIZATION STATISTICS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:

        print(
            f"\nERROR: {error}",
            file=sys.stderr
        )

        sys.exit(1)