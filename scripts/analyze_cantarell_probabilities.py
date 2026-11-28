from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    Path.home()
    / "Downloads"
    / "oilspill-detection-dataset-lfs"
)

SPLIT_FILE = DATASET_ROOT / "splits" / "test.csv"

PROBABILITY_DIR = (
    PROJECT_ROOT
    / "results"
    / "cantarell_unet_evaluation"
    / "probability_maps"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cantarell_probability_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95
]


# --------------------------------------------------
# Helper: probability statistics
# --------------------------------------------------

def get_statistics(values):

    return {
        "Pixels": len(values),
        "Mean": np.mean(values),
        "Median": np.median(values),
        "Minimum": np.min(values),
        "Maximum": np.max(values),
        "P50": np.percentile(values, 50),
        "P75": np.percentile(values, 75),
        "P90": np.percentile(values, 90),
        "P95": np.percentile(values, 95),
        "P99": np.percentile(values, 99)
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 65)
    print("CANTARELL PROBABILITY DISTRIBUTION ANALYSIS")
    print("=" * 65)

    split_df = pd.read_csv(SPLIT_FILE)

    all_probabilities = []
    all_ground_truth = []

    per_image_results = []

    # --------------------------------------------------
    # Load all probability maps and ground truths
    # --------------------------------------------------

    for _, row in split_df.iterrows():

        image_name = Path(row["image_path"]).stem

        probability_path = (
            PROBABILITY_DIR
            / f"{image_name}_probabilities.npy"
        )

        mask_path = DATASET_ROOT / row["mask_path"]

        if not probability_path.exists():
            raise FileNotFoundError(probability_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        probabilities = np.load(probability_path)

        mask = np.asarray(
            Image.open(mask_path)
        )

        ground_truth = mask > 0

        if probabilities.shape != ground_truth.shape:
            raise ValueError(
                f"Shape mismatch: {image_name}"
            )

        probabilities = probabilities.astype(
            np.float32
        )

        all_probabilities.append(
            probabilities.ravel()
        )

        all_ground_truth.append(
            ground_truth.ravel()
        )

        per_image_results.append({
            "Image": image_name,
            "Mean_Probability": float(
                probabilities.mean()
            ),
            "Median_Probability": float(
                np.median(probabilities)
            ),
            "GT_Oil_Percent": float(
                ground_truth.mean() * 100
            ),
            "Predicted_Oil_At_0.60_Percent": float(
                (probabilities >= 0.60).mean() * 100
            )
        })

        print(
            f"Loaded {image_name}: "
            f"mean={probabilities.mean():.4f}"
        )

    # --------------------------------------------------
    # Combine all images
    # --------------------------------------------------

    probabilities = np.concatenate(
        all_probabilities
    )

    ground_truth = np.concatenate(
        all_ground_truth
    )

    oil_probabilities = probabilities[
        ground_truth
    ]

    sea_probabilities = probabilities[
        ~ground_truth
    ]

    print("\nTotal pixels:", len(probabilities))

    # --------------------------------------------------
    # Overall probability statistics
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("1. OVERALL PROBABILITY DISTRIBUTION")
    print("=" * 65)

    overall_stats = get_statistics(
        probabilities
    )

    for key, value in overall_stats.items():

        if key == "Pixels":
            print(f"{key}: {value:,}")
        else:
            print(f"{key}: {value:.6f}")

    # --------------------------------------------------
    # Actual oil probability statistics
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("2. PROBABILITIES ON ACTUAL OIL PIXELS")
    print("=" * 65)

    oil_stats = get_statistics(
        oil_probabilities
    )

    for key, value in oil_stats.items():

        if key == "Pixels":
            print(f"{key}: {value:,}")
        else:
            print(f"{key}: {value:.6f}")

    # --------------------------------------------------
    # Actual sea/background probability statistics
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("3. PROBABILITIES ON SEA/BACKGROUND PIXELS")
    print("=" * 65)

    sea_stats = get_statistics(
        sea_probabilities
    )

    for key, value in sea_stats.items():

        if key == "Pixels":
            print(f"{key}: {value:,}")
        else:
            print(f"{key}: {value:.6f}")

    # --------------------------------------------------
    # Threshold analysis
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("4. THRESHOLD ANALYSIS")
    print("=" * 65)

    threshold_results = []

    for threshold in THRESHOLDS:

        predicted = probabilities >= threshold

        predicted_oil_percent = (
            predicted.mean() * 100
        )

        oil_recall = (
            (oil_probabilities >= threshold).mean()
            * 100
        )

        sea_false_positive_percent = (
            (sea_probabilities >= threshold).mean()
            * 100
        )

        threshold_results.append({
            "Threshold": threshold,
            "Predicted_Oil_Percent": predicted_oil_percent,
            "Oil_Recall_Percent": oil_recall,
            "Sea_False_Positive_Percent": (
                sea_false_positive_percent
            )
        })

        print(
            f"\nThreshold: {threshold:.2f}"
        )

        print(
            f"Predicted oil area: "
            f"{predicted_oil_percent:.4f}%"
        )

        print(
            f"Actual oil detected (recall): "
            f"{oil_recall:.4f}%"
        )

        print(
            f"Sea pixels incorrectly classified as oil: "
            f"{sea_false_positive_percent:.4f}%"
        )

    # --------------------------------------------------
    # Save reports
    # --------------------------------------------------

    pd.DataFrame(
        threshold_results
    ).to_csv(
        OUTPUT_DIR / "threshold_analysis.csv",
        index=False
    )

    pd.DataFrame(
        per_image_results
    ).to_csv(
        OUTPUT_DIR / "per_image_probability_stats.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED")
    print("=" * 65)

    print("Saved reports:")
    print(OUTPUT_DIR / "threshold_analysis.csv")
    print(OUTPUT_DIR / "per_image_probability_stats.csv")


if __name__ == "__main__":
    main()