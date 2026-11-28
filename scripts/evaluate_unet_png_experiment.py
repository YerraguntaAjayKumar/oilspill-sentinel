from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tifffile
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deep_sar_unet import UNet


# --------------------------------------------------
# Paths and settings
# --------------------------------------------------

IMAGE_DIR = (
    PROJECT_ROOT
    / "results"
    / "tiff_to_png_experiment"
    / "percentile_1_99"
)

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "val"
    / "masks"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "unet_deep_sar_sentinel_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "external_unet_png_experiment"
    / "percentile_1_99"
)

PREDICTION_DIR = OUTPUT_DIR / "predicted_masks"
THRESHOLD = 0.60


def load_mask(mask_path):
    mask = tifffile.imread(mask_path)

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    return mask > 0


def calculate_metrics(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = int(np.logical_and(prediction, target).sum())
    fp = int(np.logical_and(prediction, ~target).sum())
    fn = int(np.logical_and(~prediction, target).sum())
    tn = int(np.logical_and(~prediction, ~target).sum())

    dice = (
        2.0 * tp / (2 * tp + fp + fn)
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
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "GT_positive_pct": 100.0 * target.mean(),
        "Predicted_positive_pct": 100.0 * prediction.mean(),
    }


def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"PNG directory not found: {IMAGE_DIR}")

    if not MASK_DIR.exists():
        raise FileNotFoundError(f"Mask directory not found: {MASK_DIR}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    png_files = sorted(IMAGE_DIR.glob("*.png"))

    if not png_files:
        raise RuntimeError(f"No PNG images found in {IMAGE_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("U-NET EVALUATION: TIFF-TO-PNG EXPERIMENT")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"PNG images: {len(png_files)}")
    print(f"Threshold: {THRESHOLD}")
    print("Input normalization: uint8 PNG / 255.0")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    model = UNet().to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    rows = []
    total_tp = total_fp = total_fn = total_tn = 0
    total_gt_positive = 0
    total_predicted_positive = 0
    total_pixels = 0

    with torch.inference_mode():
        for index, png_path in enumerate(png_files, start=1):
            mask_path = MASK_DIR / f"{png_path.stem}.tif"

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Matching mask not found for {png_path.name}: "
                    f"{mask_path}"
                )

            image = np.asarray(
                Image.open(png_path).convert("L"),
                dtype=np.float32,
            )

            target = load_mask(mask_path)

            if image.shape != target.shape:
                raise ValueError(
                    f"Shape mismatch for {png_path.name}: "
                    f"PNG={image.shape}, mask={target.shape}"
                )

            # Match the PNG normalization used during training.
            image_tensor = (
                torch.from_numpy(image / 255.0)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(device)
            )

            logits = model(image_tensor)

            if logits.shape[-2:] != target.shape:
                raise ValueError(
                    f"Model output shape {tuple(logits.shape[-2:])} "
                    f"does not match mask shape {target.shape} "
                    f"for {png_path.name}"
                )

            probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()
            prediction = probabilities >= THRESHOLD

            metrics = calculate_metrics(prediction, target)

            prediction_path = PREDICTION_DIR / png_path.name
            Image.fromarray(
                prediction.astype(np.uint8) * 255,
                mode="L",
            ).save(prediction_path)

            rows.append({
                "image": png_path.name,
                **metrics,
            })

            total_tp += metrics["TP"]
            total_fp += metrics["FP"]
            total_fn += metrics["FN"]
            total_tn += metrics["TN"]

            total_gt_positive += int(target.sum())
            total_predicted_positive += int(prediction.sum())
            total_pixels += target.size

            print(
                f"[{index}/{len(png_files)}] {png_path.name} | "
                f"GT={metrics['GT_positive_pct']:.3f}% | "
                f"Pred={metrics['Predicted_positive_pct']:.3f}% | "
                f"Dice={metrics['Dice']:.4f}"
            )

    df = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "per_image_metrics.csv"
    df.to_csv(csv_path, index=False)

    denominator_dice = 2 * total_tp + total_fp + total_fn
    denominator_iou = total_tp + total_fp + total_fn

    micro_dice = (
        2 * total_tp / denominator_dice
        if denominator_dice else 1.0
    )

    micro_iou = (
        total_tp / denominator_iou
        if denominator_iou else 1.0
    )

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    positive_gt_rows = df[df["GT_positive_pct"] > 0]

    print("\n" + "=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)
    print(f"Images evaluated: {len(df)}")
    print(f"GT-positive images: {len(positive_gt_rows)}")
    print(f"GT-positive pixels: {total_gt_positive:,}")
    print(f"Predicted-positive pixels: {total_predicted_positive:,}")
    print(
        f"GT-positive pixel percentage: "
        f"{100 * total_gt_positive / total_pixels:.6f}%"
    )
    print(
        f"Predicted-positive pixel percentage: "
        f"{100 * total_predicted_positive / total_pixels:.6f}%"
    )
    print(f"TP: {total_tp:,}")
    print(f"FP: {total_fp:,}")
    print(f"FN: {total_fn:,}")
    print(f"TN: {total_tn:,}")
    print(f"Micro Dice: {micro_dice:.6f}")
    print(f"Micro IoU: {micro_iou:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")

    if not positive_gt_rows.empty:
        print(
            "Macro Dice on GT-positive images: "
            f"{positive_gt_rows['Dice'].mean():.6f}"
        )
        print(
            "Macro IoU on GT-positive images: "
            f"{positive_gt_rows['IoU'].mean():.6f}"
        )

    print(f"\nPer-image CSV: {csv_path}")
    print(f"Predicted masks: {PREDICTION_DIR}")
    print("Checkpoint and original dataset files were not modified.")


if __name__ == "__main__":
    main()
