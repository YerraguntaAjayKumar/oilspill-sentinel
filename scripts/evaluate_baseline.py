import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt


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
THRESHOLD = 0.5

MODEL_PATH = PROJECT_ROOT / "models" / "unet_baseline_best.pth"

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

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(predictions, targets):

    predictions = predictions.bool()
    targets = targets.bool()

    true_positive = (predictions & targets).sum().item()
    false_positive = (predictions & ~targets).sum().item()
    false_negative = (~predictions & targets).sum().item()
    true_negative = (~predictions & ~targets).sum().item()

    dice_denominator = (
        2 * true_positive
        + false_positive
        + false_negative
    )

    if dice_denominator == 0:
        dice = 1.0
    else:
        dice = (
            2 * true_positive
            / dice_denominator
        )

    union = (
        true_positive
        + false_positive
        + false_negative
    )

    if union == 0:
        iou = 1.0
    else:
        iou = true_positive / union

    precision_denominator = true_positive + false_positive

    if precision_denominator == 0:
        precision = 0.0
    else:
        precision = (
            true_positive
            / precision_denominator
        )

    recall_denominator = true_positive + false_negative

    if recall_denominator == 0:
        recall = 0.0
    else:
        recall = (
            true_positive
            / recall_denominator
        )

    return (
        dice,
        iou,
        precision,
        recall,
        true_positive,
        false_positive,
        false_negative,
        true_negative,
    )


# ============================================================
# START
# ============================================================

print("=" * 70)
print("OIL SPILL U-NET BASELINE EVALUATION")
print("=" * 70)

print()
print(f"Device: {DEVICE}")
print(f"Model: {MODEL_PATH}")
print(f"Threshold: {THRESHOLD}")


# ============================================================
# DATASET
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

print(f"Validation patches: {len(val_dataset)}")
print(f"Validation batches: {len(val_loader)}")


# ============================================================
# MODEL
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
# EVALUATION VARIABLES
# ============================================================

total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0

maximum_probability = 0.0

oil_example_found = False


print()
print("=" * 70)
print("RUNNING EVALUATION")
print("=" * 70)


# ============================================================
# EVALUATION LOOP
# ============================================================

with torch.no_grad():

    for batch_index, (images, masks) in enumerate(val_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # ----------------------------------------------------
        # MODEL OUTPUT
        # ----------------------------------------------------

        logits = model(images)

        # Logits -> probabilities
        probabilities = torch.sigmoid(logits)

        # Track maximum probability
        batch_max_probability = probabilities.max().item()

        if batch_max_probability > maximum_probability:
            maximum_probability = batch_max_probability

        # Probability -> binary prediction
        predictions = (
            probabilities >= THRESHOLD
        ).float()

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        (
            dice,
            iou,
            precision,
            recall,
            tp,
            fp,
            fn,
            tn,
        ) = calculate_metrics(
            predictions,
            masks
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        # ----------------------------------------------------
        # FIND AN OIL-CONTAINING EXAMPLE
        # ----------------------------------------------------

        if not oil_example_found:

            for sample_index in range(images.shape[0]):

                actual_mask = masks[
                    sample_index,
                    0
                ].cpu().numpy()

                oil_pixel_count = int(
                    actual_mask.sum()
                )

                if oil_pixel_count > 0:

                    image = images[
                        sample_index,
                        0
                    ].cpu().numpy()

                    probability_map = probabilities[
                        sample_index,
                        0
                    ].cpu().numpy()

                    predicted_mask = predictions[
                        sample_index,
                        0
                    ].cpu().numpy()

                    print()
                    print("=" * 70)
                    print("OIL-CONTAINING VALIDATION EXAMPLE")
                    print("=" * 70)

                    print()
                    print(
                        f"Oil pixels in actual mask: "
                        f"{oil_pixel_count}"
                    )

                    print()
                    print("Probability statistics:")
                    print(
                        f"Minimum: "
                        f"{probability_map.min():.6f}"
                    )
                    print(
                        f"Maximum: "
                        f"{probability_map.max():.6f}"
                    )
                    print(
                        f"Mean: "
                        f"{probability_map.mean():.6f}"
                    )
                    print(
                        f"Pixels >= {THRESHOLD}: "
                        f"{(probability_map >= THRESHOLD).sum()}"
                    )

                    # ------------------------------------------------
                    # VISUALIZATION
                    # ------------------------------------------------

                    plt.figure(figsize=(16, 4))

                    plt.subplot(1, 4, 1)
                    plt.imshow(
                        image,
                        cmap="gray"
                    )
                    plt.title("Normalized SAR")
                    plt.axis("off")

                    plt.subplot(1, 4, 2)
                    plt.imshow(
                        actual_mask,
                        cmap="gray"
                    )
                    plt.title("Actual Mask")
                    plt.axis("off")

                    plt.subplot(1, 4, 3)
                    plt.imshow(
                        probability_map,
                        cmap="gray",
                        vmin=0,
                        vmax=1
                    )
                    plt.title("Probability Map")
                    plt.axis("off")

                    plt.subplot(1, 4, 4)
                    plt.imshow(
                        predicted_mask,
                        cmap="gray"
                    )
                    plt.title("Predicted Mask")
                    plt.axis("off")

                    plt.tight_layout()

                    output_path = (
                        RESULTS_DIR
                        / "baseline_oil_example.png"
                    )

                    plt.savefig(
                        output_path,
                        dpi=150,
                        bbox_inches="tight"
                    )

                    plt.close()

                    print()
                    print(
                        "Saved oil-containing "
                        "visualization:"
                    )
                    print(output_path)

                    oil_example_found = True

        if (batch_index + 1) % 10 == 0:

            print(
                f"Processed batch "
                f"{batch_index + 1}/{len(val_loader)}"
            )


# ============================================================
# FINAL METRICS
# ============================================================

dice_denominator = (
    2 * total_tp
    + total_fp
    + total_fn
)

if dice_denominator == 0:
    dice = 1.0
else:
    dice = (
        2 * total_tp
        / dice_denominator
    )


union = (
    total_tp
    + total_fp
    + total_fn
)

if union == 0:
    iou = 1.0
else:
    iou = total_tp / union


precision_denominator = (
    total_tp
    + total_fp
)

if precision_denominator == 0:
    precision = 0.0
else:
    precision = (
        total_tp
        / precision_denominator
    )


recall_denominator = (
    total_tp
    + total_fn
)

if recall_denominator == 0:
    recall = 0.0
else:
    recall = (
        total_tp
        / recall_denominator
    )


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("BASELINE EVALUATION RESULTS")
print("=" * 70)

print()
print(f"Dice:       {dice:.4f}")
print(f"IoU:        {iou:.4f}")
print(f"Precision:  {precision:.4f}")
print(f"Recall:     {recall:.4f}")

print()
print("PIXEL COUNTS")
print("-" * 70)

print(f"True Positive:   {total_tp}")
print(f"False Positive:  {total_fp}")
print(f"False Negative:  {total_fn}")
print(f"True Negative:   {total_tn}")

print()
print("PROBABILITY ANALYSIS")
print("-" * 70)

print(
    f"Maximum probability across "
    f"validation set: {maximum_probability:.6f}"
)

print(
    f"Threshold used: {THRESHOLD:.2f}"
)

print()
print("=" * 70)
print("EVALUATION COMPLETE")
print("=" * 70)