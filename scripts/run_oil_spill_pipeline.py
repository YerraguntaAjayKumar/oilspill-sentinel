import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from PIL import Image
from scipy import ndimage


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_ROOT / "src"

DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "raw" / "deep_sar" / "images"
)

UNET_PATH = (
    PROJECT_ROOT
    / "models"
    / "unet_deep_sar_sentinel_best.pth"
)

RF_PATH = (
    PROJECT_ROOT
    / "models"
    / "oil_spill_random_forest.joblib"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results" / "oil_spill_pipeline"
)

sys.path.insert(0, str(SRC_DIR))

from deep_sar_unet import UNet


# ============================================================
# SETTINGS
# ============================================================

UNET_THRESHOLD = 0.60
RF_THRESHOLD = 0.50

MIN_REGION_AREA = 5

DEVICE = torch.device("cpu")


# These must match the features used during RF training.
FEATURES = [
    "area_pixels",
    "width_pixels",
    "height_pixels",
    "aspect_ratio",
    "perimeter_pixels",
    "compactness",
    "touches_edge",
    "relative_dark_contrast",
    "relative_std",
    "relative_p10",
    "relative_p90",
    "coefficient_variation",
]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def calculate_perimeter(mask):
    """
    Calculate the four-neighbour pixel-boundary perimeter.
    """

    horizontal = np.sum(
        mask[:, 1:] != mask[:, :-1]
    )

    vertical = np.sum(
        mask[1:, :] != mask[:-1, :]
    )

    outer = (
        np.sum(mask[0, :])
        + np.sum(mask[-1, :])
        + np.sum(mask[:, 0])
        + np.sum(mask[:, -1])
    )

    return float(
        horizontal + vertical + outer
    )


def extract_region_features(image, region_mask):
    """
    Calculate the same 12 model features used by
    extract_oil_features_v2.py.

    The image must use the same grayscale normalization
    as the U-Net inference pipeline.
    """

    region_mask = np.asarray(
        region_mask,
        dtype=bool
    )

    area = int(region_mask.sum())

    if area < MIN_REGION_AREA:
        return None

    ys, xs = np.where(region_mask)

    width = int(
        xs.max() - xs.min() + 1
    )

    height = int(
        ys.max() - ys.min() + 1
    )

    perimeter = calculate_perimeter(
        region_mask
    )

    compactness = (
        4.0 * np.pi * area / perimeter**2
        if perimeter > 0
        else 0.0
    )

    # Use the same 5x5 local-background ring
    # as the original oil feature extractor.
    dilated = ndimage.binary_dilation(
        region_mask,
        structure=np.ones(
            (5, 5),
            dtype=bool
        )
    )

    ring = dilated & ~region_mask

    if ring.sum() < 5:
        ring = ~region_mask

    region_values = image[region_mask]
    background_values = image[ring]

    if (
        len(region_values) == 0
        or len(background_values) == 0
    ):
        return None

    region_mean = float(
        region_values.mean()
    )

    region_std = float(
        region_values.std()
    )

    region_p10 = float(
        np.percentile(
            region_values,
            10
        )
    )

    region_p90 = float(
        np.percentile(
            region_values,
            90
        )
    )

    background_mean = float(
        background_values.mean()
    )

    background_std = float(
        background_values.std()
    )

    # Match the scale floor used to generate
    # oil_features_v2.csv.
    EPSILON = 1e-8
    SCALE_FLOOR = 0.01

    scale = max(
        background_std,
        SCALE_FLOOR
    )

    contrast = (
        background_mean - region_mean
    )

    touches_edge = bool(
        xs.min() == 0
        or ys.min() == 0
        or xs.max() == image.shape[1] - 1
        or ys.max() == image.shape[0] - 1
    )

    features = {
        "area_pixels": area,

        "width_pixels": width,

        "height_pixels": height,

        "aspect_ratio": (
            width / max(height, 1)
        ),

        "perimeter_pixels": perimeter,

        "compactness": compactness,

        "touches_edge": int(
            touches_edge
        ),

        "relative_dark_contrast": (
            contrast / scale
        ),

        "relative_std": (
            region_std / scale
        ),

        "relative_p10": (
            background_mean - region_p10
        ) / scale,

        "relative_p90": (
            background_mean - region_p90
        ) / scale,

        "coefficient_variation": (
            region_std
            / max(
                abs(region_mean),
                EPSILON
            )
        ),
    }

    return features


# ============================================================
# LOAD UNET
# ============================================================

def load_unet():
    """
    Load the existing trained U-Net checkpoint.
    """

    if not UNET_PATH.exists():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {UNET_PATH}"
        )

    print("Loading U-Net...")

    model = UNet()

    state_dict = torch.load(
        UNET_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        state_dict
    )

    model.to(DEVICE)
    model.eval()

    print("U-Net loaded successfully.")

    return model


# ============================================================
# LOAD RANDOM FOREST
# ============================================================

def load_random_forest():
    """
    Load the existing trained Random Forest package.
    """

    if not RF_PATH.exists():
        raise FileNotFoundError(
            f"Random Forest model not found: {RF_PATH}"
        )

    print("Loading Random Forest...")

    package = joblib.load(
        RF_PATH
    )

    model = package["model"]

    model_features = package["features"]

    threshold = package.get(
        "probability_threshold",
        RF_THRESHOLD
    )

    if model_features != FEATURES:
        raise ValueError(
            "Feature mismatch between the "
            "Random Forest package and pipeline.\n"
            f"Expected: {model_features}\n"
            f"Pipeline: {FEATURES}"
        )

    print("Random Forest loaded successfully.")
    print("Trees:", len(model.estimators_))
    print("Features:", len(model_features))
    print("RF threshold:", threshold)

    return model, threshold


# ============================================================
# READ SAR IMAGE
# ============================================================

def load_sar_image(image_path):
    """
    Read a grayscale PNG and normalize pixel values
    in the same way as the existing U-Net script.
    """

    with Image.open(image_path) as source:
        image = np.asarray(
            source.convert("L"),
            dtype=np.float32
        )

    if image.max() > 1:
        image = image / 255.0

    if image.ndim != 2:
        raise ValueError(
            f"Expected a grayscale image: {image_path}"
        )

    if not np.isfinite(image).all():
        raise ValueError(
            f"Image contains non-finite values: {image_path}"
        )

    return image


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_image(
    image_path,
    unet,
    rf_model,
    rf_threshold,
    output_dir
):
    """
    Run U-Net segmentation and Random Forest
    classification on one SAR image.
    """

    print()
    print("=" * 65)
    print("Processing:", image_path.name)
    print("=" * 65)

    image = load_sar_image(
        image_path
    )

    # --------------------------------------------------------
    # STEP 1: U-Net segmentation
    # --------------------------------------------------------

    image_tensor = torch.from_numpy(
        image
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():

        logits = unet(
            image_tensor.to(DEVICE)
        )

        probability_map = torch.sigmoid(
            logits
        ).squeeze().cpu().numpy()

    if probability_map.shape != image.shape:
        raise ValueError(
            "U-Net output shape does not match input image: "
            f"{probability_map.shape} vs {image.shape}"
        )

    binary_mask = (
        probability_map >= UNET_THRESHOLD
    )

    predicted_pixels = int(
        binary_mask.sum()
    )

    total_pixels = int(
        binary_mask.size
    )

    predicted_percentage = (
        100.0 * predicted_pixels
        / max(total_pixels, 1)
    )

    print(
        f"U-Net predicted pixels: "
        f"{predicted_pixels:,} "
        f"({predicted_percentage:.2f}%)"
    )

    # --------------------------------------------------------
    # STEP 2: Save segmentation mask
    # --------------------------------------------------------

    mask_dir = (
        output_dir / "masks"
    )

    mask_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    mask_path = (
        mask_dir
        / f"{image_path.stem}_prediction.png"
    )

    Image.fromarray(
        binary_mask.astype(np.uint8) * 255
    ).save(mask_path)

    # --------------------------------------------------------
    # STEP 3: Find connected candidate regions
    # --------------------------------------------------------

    labeled_mask, region_count = (
        ndimage.label(binary_mask)
    )

    print(
        "Connected regions found:",
        region_count
    )

    # --------------------------------------------------------
    # STEP 4: Extract features and classify
    # --------------------------------------------------------

    candidates = []

    for region_id in range(
        1,
        region_count + 1
    ):

        region_mask = (
            labeled_mask == region_id
        )

        area = int(
            region_mask.sum()
        )

        if area < MIN_REGION_AREA:
            continue

        features = extract_region_features(
            image=image,
            region_mask=region_mask
        )

        if features is None:
            continue

        candidates.append({
            "candidate_id": region_id,
            "image": image_path.name,
            **features,
        })

    image_results = []

    if candidates:

        feature_df = pd.DataFrame(
            [
                {
                    feature: candidate[feature]
                    for feature in FEATURES
                }
                for candidate in candidates
            ],
            columns=FEATURES
        )

        # Get probability for class 1: Oil-like.
        probabilities = rf_model.predict_proba(
            feature_df
        )

        oil_class_index = list(
            rf_model.classes_
        ).index(1)

        oil_probabilities = (
            probabilities[:, oil_class_index]
        )

        for candidate, oil_probability in zip(
            candidates,
            oil_probabilities
        ):

            oil_probability = float(
                oil_probability
            )

            prediction = int(
                oil_probability >= rf_threshold
            )

            area_fraction = (
                candidate["area_pixels"]
                / max(total_pixels, 1)
            )

            warnings = []

            if area_fraction >= 0.95:
                warnings.append(
                    "REGION_COVERS_AT_LEAST_95_PERCENT_OF_IMAGE"
                )

            if candidate["touches_edge"]:
                warnings.append(
                    "REGION_TOUCHES_IMAGE_EDGE"
                )

            if predicted_percentage >= 95:
                warnings.append(
                    "UNET_PREDICTS_ALMOST_ENTIRE_IMAGE"
                )

            result = {
                "image": image_path.name,

                "candidate_id": (
                    candidate["candidate_id"]
                ),

                "area_pixels": (
                    candidate["area_pixels"]
                ),

                "oil_probability": (
                    round(oil_probability, 6)
                ),

                "rf_prediction": prediction,

                "classification": (
                    "Oil-like"
                    if prediction == 1
                    else "Look-alike-like"
                ),

                "unet_predicted_percentage": (
                    round(
                        predicted_percentage,
                        4
                    )
                ),

                "warning": (
                    "; ".join(warnings)
                    if warnings
                    else ""
                ),
            }

            # Include the 12 features for later
            # inspection and reproducibility.
            for feature in FEATURES:
                result[feature] = candidate[feature]

            image_results.append(
                result
            )

            print(
                f"Candidate {candidate['candidate_id']}: "
                f"area={candidate['area_pixels']}, "
                f"oil_probability={oil_probability:.4f}, "
                f"class={result['classification']}"
            )

            if warnings:
                print(
                    "  WARNING:",
                    "; ".join(warnings)
                )

    else:
        print(
            "No candidate regions large enough to classify."
        )

    # --------------------------------------------------------
    # STEP 5: Save image-level results
    # --------------------------------------------------------

    csv_dir = (
        output_dir / "tables"
    )

    csv_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        csv_dir
        / f"{image_path.stem}_candidates.csv"
    )

    pd.DataFrame(
        image_results
    ).to_csv(
        csv_path,
        index=False
    )

    print("Saved mask:", mask_path)
    print("Saved candidate results:", csv_path)

    return image_results


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "U-Net + Random Forest oil-spill "
            "candidate detection pipeline"
        )
    )

    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT),
        help=(
            "Input SAR PNG file or directory "
            "containing SAR PNG files"
        )
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT),
        help="Output directory"
    )

    args = parser.parse_args()

    input_path = Path(
        args.input
    )

    output_dir = Path(
        args.output
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input path not found: {input_path}"
        )

    if input_path.is_file():

        image_files = [
            input_path
        ]

    else:

        image_files = sorted(
            path
            for path in input_path.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".png"
            and path.name.startswith("sentinel_")
        )

    if not image_files:
        raise RuntimeError(
            f"No supported SAR PNG images found in: {input_path}"
        )

    print("=" * 65)
    print("U-NET + RANDOM FOREST PIPELINE")
    print("=" * 65)

    print("Input images:", len(image_files))
    print("U-Net threshold:", UNET_THRESHOLD)

    unet = load_unet()

    rf_model, rf_threshold = (
        load_random_forest()
    )

    all_results = []

    for index, image_path in enumerate(
        image_files,
        start=1
    ):

        print(
            f"\nImage {index}/{len(image_files)}"
        )

        results = process_image(
            image_path=image_path,
            unet=unet,
            rf_model=rf_model,
            rf_threshold=rf_threshold,
            output_dir=output_dir
        )

        all_results.extend(
            results
        )

    # --------------------------------------------------------
    # Save combined results
    # --------------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    combined_csv = (
        output_dir
        / "all_candidate_predictions.csv"
    )

    pd.DataFrame(
        all_results
    ).to_csv(
        combined_csv,
        index=False
    )

    print()
    print("=" * 65)
    print("PIPELINE FINISHED")
    print("=" * 65)

    print("Images processed:", len(image_files))
    print("Candidates classified:", len(all_results))

    print(
        "Combined results:",
        combined_csv
    )

    print(
        "Output directory:",
        output_dir
    )

    print()
    print(
        "NOTE: Classifications are experimental "
        "oil-like candidate predictions, not "
        "confirmed oil-spill detections."
    )


if __name__ == "__main__":
    main()