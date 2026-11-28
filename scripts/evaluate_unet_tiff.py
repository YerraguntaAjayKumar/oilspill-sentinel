import csv
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from deep_sar_unet import UNet

# --------------------------------------------------
# Configuration
# --------------------------------------------------

IMAGE_DIR = PROJECT_ROOT / "data" / "processed" / "patches" / "val" / "images"
MASK_DIR = PROJECT_ROOT / "data" / "processed" / "patches" / "val" / "masks"
CHECKPOINT = PROJECT_ROOT / "models" / "unet_deep_sar_sentinel_best.pth"

OUTPUT_DIR = PROJECT_ROOT / "results" / "external_unet_evaluation"
PREDICTION_DIR = OUTPUT_DIR / "predicted_masks"

TRAIN_MEAN = -22.79381512042389
TRAIN_STD = 4.4449169709643614
THRESHOLD = 0.60

BATCH_SIZE = 1

# --------------------------------------------------
# Dataset
# --------------------------------------------------

class ValidationDataset(Dataset):
    def __init__(self):
        self.images = sorted(IMAGE_DIR.glob("*.tif"))

        if not self.images:
            raise RuntimeError(f"No TIFF images found in {IMAGE_DIR}")

        for image_path in self.images:
            mask_path = MASK_DIR / image_path.name
            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Missing mask for {image_path.name}: {mask_path}"
                )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = MASK_DIR / image_path.name

        image = tifffile.imread(image_path).astype(np.float32)
        mask = tifffile.imread(mask_path)

        if image.ndim != 2 or mask.ndim != 2:
            raise ValueError(
                f"{image_path.name}: expected 2D image and mask, "
                f"got image {image.shape}, mask {mask.shape}"
            )

        if image.shape != mask.shape:
            raise ValueError(
                f"{image_path.name}: image/mask dimensions differ: "
                f"{image.shape} vs {mask.shape}"
            )

        if not np.isfinite(image).all():
            raise ValueError(f"Non-finite image values in {image_path.name}")

        image = (image - TRAIN_MEAN) / TRAIN_STD
        mask = (mask > 0).astype(np.uint8)

        image = np.ascontiguousarray(image[None, :, :])
        mask = np.ascontiguousarray(mask)

        return torch.from_numpy(image), torch.from_numpy(mask), image_path.name


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def calculate_metrics(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    tn = int(np.count_nonzero(~prediction & ~target))

    dice_denominator = 2 * tp + fp + fn
    union = tp + fp + fn

    # If both masks are empty, assign Dice and IoU = 1.
    dice = (
        1.0 if dice_denominator == 0
        else 2 * tp / dice_denominator
    )
    iou = 1.0 if union == 0 else tp / union

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "GT_positive_pixels": int(np.count_nonzero(target)),
        "Pred_positive_pixels": int(np.count_nonzero(prediction)),
    }


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Normalization: (image - {TRAIN_MEAN}) / {TRAIN_STD}")

    model = UNet().to(device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )

    # Support either a raw state_dict or a checkpoint dictionary.
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    # Remove DataParallel prefix if present.
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    dataset = ValidationDataset()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"Validation images: {len(dataset)}")
    print("Starting evaluation...")

    rows = []
    total_tp = total_fp = total_fn = total_tn = 0
    total_gt_pixels = total_pred_pixels = total_pixels = 0

    with torch.inference_mode():
        for index, (images, masks, names) in enumerate(loader, start=1):
            images = images.to(device)
            masks_np = masks.cpu().numpy()[0].astype(np.uint8)
            name = names[0]

            logits = model(images)
            probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

            prediction = (probabilities >= THRESHOLD).astype(np.uint8)

            metrics = calculate_metrics(prediction, masks_np)
            gt_pixels = prediction.size
            total_pixels += gt_pixels

            total_tp += metrics["TP"]
            total_fp += metrics["FP"]
            total_fn += metrics["FN"]
            total_tn += metrics["TN"]
            total_gt_pixels += metrics["GT_positive_pixels"]
            total_pred_pixels += metrics["Pred_positive_pixels"]

            # Save binary mask as 0/255 TIFF.
            prediction_path = PREDICTION_DIR / name
            tifffile.imwrite(
                prediction_path,
                prediction * 255,
                photometric="minisblack"
            )

            row = {
                "filename": name,
                "threshold": THRESHOLD,
                "image_height": int(prediction.shape[0]),
                "image_width": int(prediction.shape[1]),
                "GT_positive_percent": (
                    100 * metrics["GT_positive_pixels"] / gt_pixels
                ),
                "Pred_positive_percent": (
                    100 * metrics["Pred_positive_pixels"] / gt_pixels
                ),
                **metrics,
            }
            rows.append(row)

            if index % 10 == 0 or index == len(dataset):
                print(
                    f"[{index}/{len(dataset)}] {name} | "
                    f"GT oil pixels={metrics['GT_positive_pixels']} | "
                    f"predicted oil pixels={metrics['Pred_positive_pixels']} | "
                    f"Dice={metrics['Dice']:.4f}"
                )

    # Micro metrics pool pixel counts over the entire dataset.
    micro_dice = (
        2 * total_tp / (2 * total_tp + total_fp + total_fn)
        if 2 * total_tp + total_fp + total_fn else 1.0
    )
    micro_iou = (
        total_tp / (total_tp + total_fp + total_fn)
        if total_tp + total_fp + total_fn else 1.0
    )
    micro_precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0
    )
    micro_recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0
    )

    # Foreground-only macro scores avoid empty masks dominating the mean.
    positive_rows = [r for r in rows if r["GT_positive_pixels"] > 0]
    macro_dice_positive = (
        float(np.mean([r["Dice"] for r in positive_rows]))
        if positive_rows else 0.0
    )
    macro_iou_positive = (
        float(np.mean([r["IoU"] for r in positive_rows]))
        if positive_rows else 0.0
    )

    summary = {
        "images": len(rows),
        "images_with_GT_oil": len(positive_rows),
        "empty_GT_images": len(rows) - len(positive_rows),
        "threshold": THRESHOLD,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "TN": total_tn,
        "micro_Dice": micro_dice,
        "micro_IoU": micro_iou,
        "micro_Precision": micro_precision,
        "micro_Recall": micro_recall,
        "macro_Dice_GT_positive_images": macro_dice_positive,
        "macro_IoU_GT_positive_images": macro_iou_positive,
        "GT_positive_pixels": total_gt_pixels,
        "Pred_positive_pixels": total_pred_pixels,
        "GT_positive_percent": 100 * total_gt_pixels / total_pixels,
        "Pred_positive_percent": 100 * total_pred_pixels / total_pixels,
    }

    per_image_csv = OUTPUT_DIR / "per_image_metrics.csv"
    with per_image_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_csv = OUTPUT_DIR / "summary_metrics.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print("\n" + "=" * 60)
    print("EXTERNAL U-NET VALIDATION RESULTS")
    print("=" * 60)
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print(f"\nPredicted masks: {PREDICTION_DIR}")
    print(f"Per-image metrics: {per_image_csv}")
    print(f"Summary metrics: {summary_csv}")
    print("\nEvaluation complete. Model weights were not modified.")


if __name__ == "__main__":
    main()
