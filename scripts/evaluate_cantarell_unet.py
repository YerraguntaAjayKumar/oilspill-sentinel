
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ROOT = (
    Path.home()
    / "Downloads"
    / "oilspill-detection-dataset-lfs"
)

SPLIT_FILE = DATASET_ROOT / "splits" / "test.csv"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "unet_deep_sar_sentinel_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cantarell_unet_evaluation"
)

PREDICTION_DIR = OUTPUT_DIR / "predicted_masks"
PROBABILITY_DIR = OUTPUT_DIR / "probability_maps"

# --------------------------------------------------
# Evaluation configuration
# --------------------------------------------------

PATCH_SIZE = 256
STRIDE = 192
THRESHOLD = 0.60

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# --------------------------------------------------
# Import model architecture
# --------------------------------------------------

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src")
)

from deep_sar_unet import UNet


# --------------------------------------------------
# Generate patch positions
# --------------------------------------------------

def get_patch_positions(length):

    if length < PATCH_SIZE:
        raise ValueError(
            f"Image dimension {length} is smaller "
            f"than patch size {PATCH_SIZE}"
        )

    positions = list(
        range(
            0,
            length - PATCH_SIZE + 1,
            STRIDE
        )
    )

    last_position = length - PATCH_SIZE

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

def load_model():

    print("\nLoading trained Deep-SAR U-Net...")

    model = UNet()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict):

        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    print(f"Model loaded successfully.")
    print(f"Device: {DEVICE}")

    return model


# --------------------------------------------------
# Predict probabilities for one image
# --------------------------------------------------

def predict_image(model, image):

    height, width = image.shape

    probability_sum = np.zeros(
        (height, width),
        dtype=np.float32
    )

    coverage_count = np.zeros(
        (height, width),
        dtype=np.float32
    )

    y_positions = get_patch_positions(height)
    x_positions = get_patch_positions(width)

    for y in y_positions:

        for x in x_positions:

            patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patch_tensor = torch.from_numpy(
                patch
            ).unsqueeze(0).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():

                logits = model(patch_tensor)

                probabilities = torch.sigmoid(
                    logits
                )[0, 0].cpu().numpy()

            probability_sum[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += probabilities

            coverage_count[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += 1

    averaged_probabilities = (
        probability_sum / coverage_count
    )

    return averaged_probabilities


# --------------------------------------------------
# Calculate segmentation metrics
# --------------------------------------------------

def calculate_metrics(ground_truth, prediction):

    tp = np.logical_and(
        ground_truth,
        prediction
    ).sum()

    fp = np.logical_and(
        ~ground_truth,
        prediction
    ).sum()

    fn = np.logical_and(
        ground_truth,
        ~prediction
    ).sum()

    tn = np.logical_and(
        ~ground_truth,
        ~prediction
    ).sum()

    dice = (
        (2 * tp) / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0
        else 1.0
    )

    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0
        else 1.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Dice": float(dice),
        "IoU": float(iou),
        "Precision": float(precision),
        "Recall": float(recall),
        "GT_Positive_Percent": float(
            ground_truth.mean() * 100
        ),
        "Predicted_Positive_Percent": float(
            prediction.mean() * 100
        )
    }


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():

    print("=" * 65)
    print("CANTARELL DATASET - DEEP-SAR U-NET EVALUATION")
    print("=" * 65)

    # Check paths

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}"
        )

    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Test CSV not found: {SPLIT_FILE}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    # Create output directories

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROBABILITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Read official test split

    split_df = pd.read_csv(SPLIT_FILE)

    required_columns = {
        "sample_id",
        "image_path",
        "mask_path"
    }

    missing_columns = (
        required_columns - set(split_df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    image_paths = split_df["image_path"].tolist()
    mask_paths = split_df["mask_path"].tolist()

    print(f"\nOfficial test images: {len(image_paths)}")
    print(f"Patch size: {PATCH_SIZE}")
    print(f"Stride: {STRIDE}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Device: {DEVICE}")

    # Load model

    model = load_model()

    results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    positive_image_dice = []
    positive_image_iou = []

    # --------------------------------------------------
    # Evaluate each test image
    # --------------------------------------------------

    for image_rel, mask_rel in tqdm(
        zip(image_paths, mask_paths),
        total=len(image_paths),
        desc="Evaluating images"
    ):

        image_path = DATASET_ROOT / image_rel
        mask_path = DATASET_ROOT / mask_rel

        image_name = Path(image_rel).stem

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Mask not found: {mask_path}"
            )

        # Load image as grayscale

        image = np.asarray(
            Image.open(image_path).convert("L"),
            dtype=np.float32
        )

        # Same input scaling used during training:
        # uint8 grayscale values divided by 255.

        image = image / 255.0

        # Load ground-truth mask.
        # Cantarell benchmark treats both labels 1 and 2
        # as positive; label 0 represents SEA.

        mask_array = np.asarray(
            Image.open(mask_path)
        )

        ground_truth = mask_array > 0

        if image.shape != ground_truth.shape:
            raise ValueError(
                f"Image/mask shape mismatch for {image_name}: "
                f"{image.shape} vs {ground_truth.shape}"
            )

        # Predict full image using overlapping patches

        probabilities = predict_image(
            model,
            image
        )

        prediction = (
            probabilities >= THRESHOLD
        )

        # Calculate metrics

        metrics = calculate_metrics(
            ground_truth,
            prediction
        )

        metrics["Image"] = image_name

        results.append(metrics)

        # Accumulate global counts

        total_tp += metrics["TP"]
        total_fp += metrics["FP"]
        total_fn += metrics["FN"]
        total_tn += metrics["TN"]

        if ground_truth.any():

            positive_image_dice.append(
                metrics["Dice"]
            )

            positive_image_iou.append(
                metrics["IoU"]
            )

        # Save binary prediction

        prediction_image = (
            prediction.astype(np.uint8) * 255
        )

        Image.fromarray(
            prediction_image
        ).save(
            PREDICTION_DIR / f"{image_name}_prediction.png"
        )

        # Save probability map

        np.save(
            PROBABILITY_DIR / f"{image_name}_probabilities.npy",
            probabilities
        )

        print(
            f"\n{image_name}: "
            f"Dice={metrics['Dice']:.4f}, "
            f"IoU={metrics['IoU']:.4f}, "
            f"Precision={metrics['Precision']:.4f}, "
            f"Recall={metrics['Recall']:.4f}"
        )

    # --------------------------------------------------
    # Calculate overall micro metrics
    # --------------------------------------------------

    total_pixels = (
        total_tp + total_fp + total_fn + total_tn
    )

    dice = (
        (2 * total_tp)
        / (2 * total_tp + total_fp + total_fn)
        if (2 * total_tp + total_fp + total_fn) > 0
        else 1.0
    )

    iou = (
        total_tp
        / (total_tp + total_fp + total_fn)
        if (total_tp + total_fp + total_fn) > 0
        else 1.0
    )

    precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0
        else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0
        else 0.0
    )

    gt_positive_percent = (
        (total_tp + total_fn) / total_pixels * 100
        if total_pixels > 0
        else 0.0
    )

    predicted_positive_percent = (
        (total_tp + total_fp) / total_pixels * 100
        if total_pixels > 0
        else 0.0
    )

    # --------------------------------------------------
    # Save per-image results
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    results_csv = OUTPUT_DIR / "per_image_metrics.csv"

    results_df.to_csv(
        results_csv,
        index=False
    )

    # --------------------------------------------------
    # Print final report
    # --------------------------------------------------

    print("\n")
    print("=" * 65)
    print("FINAL CANTARELL TEST RESULTS")
    print("=" * 65)

    print(f"Test images: {len(results)}")
    print(f"Total pixels: {total_pixels:,}")

    print("\nPixel counts:")
    print(f"TP: {total_tp:,}")
    print(f"FP: {total_fp:,}")
    print(f"FN: {total_fn:,}")
    print(f"TN: {total_tn:,}")

    print("\nMicro metrics:")
    print(f"Dice:      {dice:.6f}")
    print(f"IoU:       {iou:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall:    {recall:.6f}")

    print("\nPositive pixel percentages:")
    print(f"Ground truth: {gt_positive_percent:.4f}%")
    print(f"Prediction:   {predicted_positive_percent:.4f}%")

    if positive_image_dice:

        print("\nMacro metrics (positive images only):")

        print(
            "Dice:",
            f"{np.mean(positive_image_dice):.6f}"
        )

        print(
            "IoU:",
            f"{np.mean(positive_image_iou):.6f}"
        )

    print("\nSaved outputs:")
    print(f"Per-image metrics: {results_csv}")
    print(f"Predicted masks:   {PREDICTION_DIR}")
    print(f"Probability maps:  {PROBABILITY_DIR}")

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

