import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from src.dataset import OilSpillDataset
from src.unet import UNet


# ============================================================
# SETTINGS
# ============================================================

BATCH_SIZE = 4

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "unet_weighted_oversampled_best.pth"
)

VAL_IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "val"
    / "images"
)

VAL_MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "val"
    / "masks"
)

DEVICE = torch.device("cpu")

THRESHOLDS = [
    0.01,
    0.05,
    0.10,
    0.15,
    0.20,
    0.30,
    0.40,
    0.50,
]


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_counts(predictions, targets):

    predictions = predictions.bool()
    targets = targets.bool()

    true_positive = (predictions & targets).sum().item()
    false_positive = (predictions & ~targets).sum().item()
    false_negative = (~predictions & targets).sum().item()

    return true_positive, false_positive, false_negative


def calculate_metrics(tp, fp, fn):

    # Dice
    dice_denominator = (
        2 * tp + fp + fn
    )

    if dice_denominator == 0:
        dice = 1.0
    else:
        dice = (
            2 * tp
            / dice_denominator
        )

    # IoU
    iou_denominator = (
        tp + fp + fn
    )

    if iou_denominator == 0:
        iou = 1.0
    else:
        iou = (
            tp
            / iou_denominator
        )

    # Precision
    precision_denominator = (
        tp + fp
    )

    if precision_denominator == 0:
        precision = 0.0
    else:
        precision = (
            tp
            / precision_denominator
        )

    # Recall
    recall_denominator = (
        tp + fn
    )

    if recall_denominator == 0:
        recall = 0.0
    else:
        recall = (
            tp
            / recall_denominator
        )

    return dice, iou, precision, recall


# ============================================================
# START
# ============================================================

print("=" * 70)
print("OIL SPILL U-NET THRESHOLD SWEEP")
print("=" * 70)

print()
print(f"Device: {DEVICE}")
print(f"Model: {MODEL_PATH}")

print()
print("Thresholds:")
print(THRESHOLDS)


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print()
print("Loading validation dataset...")

val_dataset = OilSpillDataset(
    image_dir=str(VAL_IMAGE_DIR),
    mask_dir=str(VAL_MASK_DIR),
    augment=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(
    f"Validation patches: "
    f"{len(val_dataset)}"
)

print(
    f"Validation batches: "
    f"{len(val_loader)}"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print()
print("Loading trained model...")

model = UNet().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.eval()

print("Model loaded successfully.")


# ============================================================
# STORAGE FOR EACH THRESHOLD
# ============================================================

results = {}

for threshold in THRESHOLDS:
    results[threshold] = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }


# ============================================================
# RUN MODEL ON VALIDATION SET
# ============================================================

print()
print("=" * 70)
print("GENERATING PROBABILITY MAPS")
print("=" * 70)

with torch.no_grad():

    for batch_index, (images, masks) in enumerate(
        val_loader
    ):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # ----------------------------------------------------
        # U-NET
        # ----------------------------------------------------

        logits = model(images)

        # ----------------------------------------------------
        # LOGITS -> PROBABILITIES
        # ----------------------------------------------------

        probabilities = torch.sigmoid(logits)

        # ----------------------------------------------------
        # TEST EVERY THRESHOLD
        # ----------------------------------------------------

        for threshold in THRESHOLDS:

            predictions = (
                probabilities >= threshold
            ).float()

            tp, fp, fn = calculate_counts(
                predictions,
                masks
            )

            results[threshold]["tp"] += tp
            results[threshold]["fp"] += fp
            results[threshold]["fn"] += fn

        if (batch_index + 1) % 10 == 0:

            print(
                f"Processed batch "
                f"{batch_index + 1}/"
                f"{len(val_loader)}"
            )


# ============================================================
# PRINT RESULTS
# ============================================================

print()
print("=" * 70)
print("THRESHOLD SWEEP RESULTS")
print("=" * 70)

print()

print(
    f"{'Threshold':<12}"
    f"{'Dice':<12}"
    f"{'IoU':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
)

print("-" * 60)

for threshold in THRESHOLDS:

    tp = results[threshold]["tp"]
    fp = results[threshold]["fp"]
    fn = results[threshold]["fn"]

    dice, iou, precision, recall = (
        calculate_metrics(
            tp,
            fp,
            fn
        )
    )

    print(
        f"{threshold:<12.2f}"
        f"{dice:<12.4f}"
        f"{iou:<12.4f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
    )


# ============================================================
# BEST DICE THRESHOLD
# ============================================================

best_threshold = None
best_dice = -1.0

for threshold in THRESHOLDS:

    tp = results[threshold]["tp"]
    fp = results[threshold]["fp"]
    fn = results[threshold]["fn"]

    dice, iou, precision, recall = (
        calculate_metrics(
            tp,
            fp,
            fn
        )
    )

    if dice > best_dice:

        best_dice = dice
        best_threshold = threshold


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("THRESHOLD SWEEP SUMMARY")
print("=" * 70)

print()
print(
    f"Best Dice threshold: "
    f"{best_threshold:.2f}"
)

print(
    f"Best Dice: "
    f"{best_dice:.4f}"
)

print()
print(
    "IMPORTANT: This does NOT retrain the model."
)

print(
    "We are only changing the probability "
    "cutoff used to create the binary mask."
)

print()
print("=" * 70)
print("THRESHOLD SWEEP COMPLETE")
print("=" * 70)