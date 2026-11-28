import os
import numpy as np
import pandas as pd
from PIL import Image


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATASET_ROOT = os.path.join(
    os.path.expanduser("~"),
    "Downloads",
    "oilspill-detection-dataset-lfs"
)

MASK_DIR = os.path.join(
    DATASET_ROOT,
    "IMAGES",
    "LABELS-1D"
)

PROBABILITY_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "cantarell_unet_evaluation",
    "probability_maps"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "cantarell_histmatch_experiment"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==================================================
# CONFIGURATION
# ==================================================

IMAGE_NAMES = [
    "IMG_26_TILE_001",
    "IMG_26_TILE_003",
    "IMG_07_TILE_004",
    "IMG_17_TILE_006",
    "IMG_07_TILE_001",
    "IMG_07_TILE_003",
]

THRESHOLDS = np.round(
    np.arange(0.05, 1.00, 0.05),
    2
)


# ==================================================
# METRICS
# ==================================================

def calculate_metrics(probability, ground_truth, threshold):

    prediction = probability >= threshold

    tp = int(np.sum(prediction & ground_truth))
    fp = int(np.sum(prediction & ~ground_truth))
    fn = int(np.sum(~prediction & ground_truth))
    tn = int(np.sum(~prediction & ~ground_truth))

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn

    dice = (
        2 * tp / dice_denominator
        if dice_denominator else 0
    )

    iou = (
        tp / iou_denominator
        if iou_denominator else 0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    return {
        "Threshold": float(threshold),
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Predicted_Oil_Percentage": float(
            prediction.mean() * 100
        )
    }


# ==================================================
# MAIN
# ==================================================

def main():

    all_results = []
    best_results = []

    print("\nFINAL PER-IMAGE THRESHOLD ANALYSIS")
    print("=" * 90)

    for image_name in IMAGE_NAMES:

        mask_path = os.path.join(
            MASK_DIR,
            image_name + "_1D.png"
        )

        probability_path = os.path.join(
            PROBABILITY_DIR,
            image_name + "_probabilities.npy"
        )

        if not os.path.exists(mask_path):
            print(f"Missing mask: {mask_path}")
            continue

        if not os.path.exists(probability_path):
            print(f"Missing probability map: {probability_path}")
            continue

        mask = np.asarray(
            Image.open(mask_path)
        ) > 0

        probability = np.load(probability_path)

        if mask.shape != probability.shape:
            print(f"Shape mismatch: {image_name}")
            continue

        if not mask.any() or mask.all():
            print(f"Invalid mask: {image_name}")
            continue

        print(f"\nProcessing: {image_name}")

        image_results = []

        for threshold in THRESHOLDS:

            metrics = calculate_metrics(
                probability,
                mask,
                threshold
            )

            metrics["Image"] = image_name

            image_results.append(metrics)
            all_results.append(metrics)

        image_df = pd.DataFrame(image_results)

        # Diagnostic optimum using ground truth.
        # Not a deployment threshold.
        best_row = image_df.loc[
            image_df["Dice"].idxmax()
        ]

        best_results.append(best_row.to_dict())

        baseline_row = image_df.loc[
            np.isclose(image_df["Threshold"], 0.60)
        ].iloc[0]

        print(
            f"Dice at 0.60: {baseline_row['Dice']:.4f}"
        )

        print(
            f"Best diagnostic threshold: "
            f"{best_row['Threshold']:.2f}"
        )

        print(
            f"Best diagnostic Dice: "
            f"{best_row['Dice']:.4f}"
        )

        print(
            f"Precision: {best_row['Precision']:.4f} | "
            f"Recall: {best_row['Recall']:.4f}"
        )

    if not all_results:
        print("\nNo valid results generated.")
        return

    # --------------------------------------------------
    # Save complete threshold results
    # --------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "final_threshold_all_results.csv"
        ),
        index=False
    )

    # --------------------------------------------------
    # Save best threshold for each image
    # --------------------------------------------------

    best_df = pd.DataFrame(best_results)

    best_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "final_threshold_best_per_image.csv"
        ),
        index=False
    )

    # --------------------------------------------------
    # Compare fixed threshold with diagnostic optimum
    # --------------------------------------------------

    comparison = best_df[
        [
            "Image",
            "Threshold",
            "Dice",
            "Precision",
            "Recall",
            "Predicted_Oil_Percentage"
        ]
    ].rename(
        columns={
            "Threshold": "Best_Threshold",
            "Dice": "Best_Dice",
            "Precision": "Best_Precision",
            "Recall": "Best_Recall"
        }
    )

    baseline = results_df[
        np.isclose(results_df["Threshold"], 0.60)
    ][
        [
            "Image",
            "Dice",
            "Precision",
            "Recall"
        ]
    ].rename(
        columns={
            "Dice": "Dice_At_060",
            "Precision": "Precision_At_060",
            "Recall": "Recall_At_060"
        }
    )

    comparison = comparison.merge(
        baseline,
        on="Image",
        how="left"
    )

    comparison["Dice_Improvement"] = (
        comparison["Best_Dice"]
        - comparison["Dice_At_060"]
    )

    comparison.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "final_threshold_comparison.csv"
        ),
        index=False
    )

    # --------------------------------------------------
    # Macro-average Dice for every threshold
    # --------------------------------------------------

    macro_summary = (
        results_df.groupby("Threshold")
        .agg(
            Macro_Dice=("Dice", "mean"),
            Macro_IoU=("IoU", "mean"),
            Macro_Precision=("Precision", "mean"),
            Macro_Recall=("Recall", "mean"),
            Mean_Predicted_Oil=("Predicted_Oil_Percentage", "mean")
        )
        .reset_index()
    )

    macro_summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "final_threshold_macro_summary.csv"
        ),
        index=False
    )

    macro_best = macro_summary.loc[
        macro_summary["Macro_Dice"].idxmax()
    ]

    # --------------------------------------------------
    # Final report
    # --------------------------------------------------

    print("\n" + "=" * 90)
    print("BEST THRESHOLD PER IMAGE")
    print("=" * 90)

    print(
        comparison.to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("MACRO-AVERAGE THRESHOLD SUMMARY")
    print("=" * 90)

    print(
        macro_summary.to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("FINAL DIAGNOSTIC RESULT")
    print("=" * 90)

    print(
        f"Best shared threshold: "
        f"{macro_best['Threshold']:.2f}"
    )

    print(
        f"Best macro Dice: "
        f"{macro_best['Macro_Dice']:.4f}"
    )

    print("\nFiles saved in:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- final_threshold_all_results.csv")
    print("- final_threshold_best_per_image.csv")
    print("- final_threshold_comparison.csv")
    print("- final_threshold_macro_summary.csv")


if __name__ == "__main__":
    main()
