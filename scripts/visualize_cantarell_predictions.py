from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cantarell_unet_evaluation"
)

PREDICTION_DIR = RESULT_DIR / "predicted_masks"

PROBABILITY_DIR = RESULT_DIR / "probability_maps"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "cantarell_visual_inspection"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

THRESHOLD = 0.60


# --------------------------------------------------
# Create overlay
# --------------------------------------------------

def create_overlay(image, ground_truth, prediction):

    # Convert grayscale image into RGB
    overlay = np.stack(
        [image, image, image],
        axis=-1
    ).astype(np.float32)

    # True positives: Green
    tp = ground_truth & prediction

    # False positives: Red
    fp = ~ground_truth & prediction

    # False negatives: Blue
    fn = ground_truth & ~prediction

    # Apply colors with transparency
    alpha = 0.65

    overlay[tp] = (
        (1 - alpha) * overlay[tp]
        + alpha * np.array([0, 255, 0])
    )

    overlay[fp] = (
        (1 - alpha) * overlay[fp]
        + alpha * np.array([255, 0, 0])
    )

    overlay[fn] = (
        (1 - alpha) * overlay[fn]
        + alpha * np.array([0, 0, 255])
    )

    return np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 65)
    print("CANTARELL VISUAL INSPECTION")
    print("=" * 65)

    split_df = pd.read_csv(SPLIT_FILE)

    contact_sheet_items = []

    for _, row in split_df.iterrows():

        image_name = Path(
            row["image_path"]
        ).stem

        image_path = DATASET_ROOT / row["image_path"]

        mask_path = DATASET_ROOT / row["mask_path"]

        prediction_path = (
            PREDICTION_DIR
            / f"{image_name}_prediction.png"
        )

        probability_path = (
            PROBABILITY_DIR
            / f"{image_name}_probabilities.npy"
        )

        # Check files

        for path in [
            image_path,
            mask_path,
            prediction_path,
            probability_path
        ]:

            if not path.exists():
                raise FileNotFoundError(path)

        # Load original image

        image = np.asarray(
            Image.open(image_path).convert("L")
        )

        # Load ground truth

        ground_truth = (
            np.asarray(
                Image.open(mask_path)
            ) > 0
        )

        # Load prediction

        prediction = (
            np.asarray(
                Image.open(prediction_path).convert("L")
            ) > 0
        )

        # Load probability map

        probabilities = np.load(
            probability_path
        )

        if not (
            image.shape
            == ground_truth.shape
            == prediction.shape
            == probabilities.shape
        ):
            raise ValueError(
                f"Shape mismatch in {image_name}"
            )

        # Calculate pixel categories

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

        dice = (
            2 * tp / (2 * tp + fp + fn)
            if (2 * tp + fp + fn) > 0
            else 1.0
        )

        # Generate overlay

        overlay = create_overlay(
            image,
            ground_truth,
            prediction
        )

        # --------------------------------------------------
        # Individual four-panel visualization
        # --------------------------------------------------

        fig, axes = plt.subplots(
            1,
            4,
            figsize=(20, 6)
        )

        axes[0].imshow(
            image,
            cmap="gray"
        )

        axes[0].set_title(
            "Original SAR Image"
        )

        axes[1].imshow(
            ground_truth,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[1].set_title(
            "Ground Truth"
        )

        axes[2].imshow(
            prediction,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[2].set_title(
            "U-Net Prediction"
        )

        axes[3].imshow(
            overlay
        )

        axes[3].set_title(
            "Overlay: TP / FP / FN"
        )

        fig.suptitle(
            f"{image_name} | Dice: {dice:.4f}",
            fontsize=15
        )

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()

        output_path = (
            OUTPUT_DIR
            / f"{image_name}_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        # --------------------------------------------------
        # Store thumbnail for contact sheet
        # --------------------------------------------------

        thumbnail = Image.fromarray(
            overlay
        ).resize(
            (320, 240)
        )

        contact_sheet_items.append(
            (image_name, thumbnail, dice)
        )

        print(
            f"Saved {image_name}: Dice={dice:.4f}"
        )

    # --------------------------------------------------
    # Create contact sheet
    # --------------------------------------------------

    columns = 4
    rows = int(
        np.ceil(len(contact_sheet_items) / columns)
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, rows * 3.5)
    )

    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for index, (name, thumbnail, dice) in enumerate(
        contact_sheet_items
    ):

        axes[index].imshow(thumbnail)

        axes[index].set_title(
            f"{name}\nDice: {dice:.4f}",
            fontsize=9
        )

        axes[index].axis("off")

    fig.suptitle(
        "Cantarell U-Net Prediction Overlays",
        fontsize=18
    )

    plt.tight_layout()

    contact_sheet_path = (
        OUTPUT_DIR
        / "cantarell_contact_sheet.png"
    )

    plt.savefig(
        contact_sheet_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n" + "=" * 65)
    print("VISUALIZATION COMPLETED")
    print("=" * 65)

    print("Individual comparisons:")
    print(OUTPUT_DIR)

    print("\nContact sheet:")
    print(contact_sheet_path)


if __name__ == "__main__":
    main()