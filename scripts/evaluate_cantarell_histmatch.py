import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_cantarell_unet as baseline


# --------------------------------------------------
# Paths and settings
# --------------------------------------------------

DATASET_ROOT = Path(baseline.DATASET_ROOT)
SPLIT_FILE = Path(baseline.SPLIT_FILE)

REFERENCE_DIR = PROJECT_ROOT / "data" / "raw" / "deep_sar" / "images"

OUTPUT_DIR = PROJECT_ROOT / "results" / "cantarell_histmatch_experiment"
ADJUSTED_DIR = OUTPUT_DIR / "adjusted_images"
PROBABILITY_DIR = OUTPUT_DIR / "probability_maps"
PREDICTION_DIR = OUTPUT_DIR / "predicted_masks"

for directory in [ADJUSTED_DIR, PROBABILITY_DIR, PREDICTION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Build reference distribution from 10 Deep-SAR PNGs
# --------------------------------------------------

reference_files = sorted(REFERENCE_DIR.glob("*.png"))

if len(reference_files) != 10:
    raise RuntimeError(
        f"Expected 10 Deep-SAR reference PNGs, found {len(reference_files)} "
        f"in {REFERENCE_DIR}"
    )

reference_pixels = np.concatenate([
    np.asarray(Image.open(path).convert("L"), dtype=np.uint8).ravel()
    for path in reference_files
])

reference_values, reference_counts = np.unique(
    reference_pixels, return_counts=True
)

reference_cdf = np.cumsum(reference_counts, dtype=np.float64)
reference_cdf /= reference_cdf[-1]

print("Deep-SAR reference images:", len(reference_files))
print("Reference pixels:", len(reference_pixels))


# --------------------------------------------------
# Histogram matching
# --------------------------------------------------

def match_histogram(source_image):
    source_values, source_counts = np.unique(
        source_image, return_counts=True
    )

    source_cdf = np.cumsum(source_counts, dtype=np.float64)
    source_cdf /= source_cdf[-1]

    mapped_values = np.interp(
        source_cdf,
        reference_cdf,
        reference_values
    )

    matched = np.interp(
        source_image.astype(np.float64),
        source_values,
        mapped_values
    )

    return np.clip(np.rint(matched), 0, 255).astype(np.uint8)


# --------------------------------------------------
# Load the same model and test CSV
# --------------------------------------------------

test_data = pd.read_csv(SPLIT_FILE)

if len(test_data) != 22:
    raise RuntimeError(
        f"Expected 22 test samples, found {len(test_data)}"
    )

model = baseline.load_model()

all_metrics = []
total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0

threshold = baseline.THRESHOLD

print("\nThreshold:", threshold)
print("Test images:", len(test_data))
print("Starting histogram-matched evaluation...\n")


# --------------------------------------------------
# Evaluate all 22 test images
# --------------------------------------------------

for _, row in tqdm(test_data.iterrows(), total=len(test_data)):

    sample_id = str(row["sample_id"])

    image_path = DATASET_ROOT / row["image_path"]
    mask_path = DATASET_ROOT / row["mask_path"]

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    # Original Cantarell image
    original = np.asarray(
        Image.open(image_path).convert("L"),
        dtype=np.uint8
    )

    # Apply histogram matching
    adjusted = match_histogram(original)

    # Save adjusted image separately
    Image.fromarray(adjusted).save(
        ADJUSTED_DIR / f"{sample_id}_matched.png"
    )

    # Use the same input scaling as the baseline
    model_input = adjusted.astype(np.float32) / 255.0

    # Reuse the existing patch-based prediction function
    probabilities = baseline.predict_image(model, model_input)

    prediction = probabilities >= threshold

    # Same ground-truth interpretation as baseline
    mask_array = np.asarray(Image.open(mask_path))
    ground_truth = mask_array > 0

    if prediction.shape != ground_truth.shape:
        raise RuntimeError(
            f"Shape mismatch for {sample_id}: "
            f"prediction={prediction.shape}, "
            f"ground_truth={ground_truth.shape}"
        )

    # Reuse the baseline metric function
    metrics = baseline.calculate_metrics(
        ground_truth,
        prediction
    )

    metrics["sample_id"] = sample_id
    all_metrics.append(metrics)

    # Accumulate confusion-matrix counts
    total_tp += int(np.sum(prediction & ground_truth))
    total_fp += int(np.sum(prediction & ~ground_truth))
    total_fn += int(np.sum(~prediction & ground_truth))
    total_tn += int(np.sum(~prediction & ~ground_truth))

    # Save probability map and binary prediction
    np.save(
        PROBABILITY_DIR / f"{sample_id}_probabilities.npy",
        probabilities
    )

    Image.fromarray(
        (prediction.astype(np.uint8) * 255)
    ).save(
        PREDICTION_DIR / f"{sample_id}_prediction.png"
    )


# --------------------------------------------------
# Save per-image metrics
# --------------------------------------------------

metrics_df = pd.DataFrame(all_metrics)
metrics_df.to_csv(
    OUTPUT_DIR / "per_image_metrics.csv",
    index=False
)


# --------------------------------------------------
# Calculate overall pixel-level metrics
# --------------------------------------------------

def safe_divide(a, b):
    return a / b if b else 0.0


dice = safe_divide(
    2 * total_tp,
    2 * total_tp + total_fp + total_fn
)

iou = safe_divide(
    total_tp,
    total_tp + total_fp + total_fn
)

precision = safe_divide(
    total_tp,
    total_tp + total_fp
)

recall = safe_divide(
    total_tp,
    total_tp + total_fn
)

total_pixels = total_tp + total_fp + total_fn + total_tn

summary = {
    "Test images": len(test_data),
    "Threshold": threshold,
    "TP": total_tp,
    "FP": total_fp,
    "FN": total_fn,
    "TN": total_tn,
    "Dice": dice,
    "IoU": iou,
    "Precision": precision,
    "Recall": recall,
    "Ground truth oil %": 100 * safe_divide(
        total_tp + total_fn, total_pixels
    ),
    "Predicted oil %": 100 * safe_divide(
        total_tp + total_fp, total_pixels
    ),
}

summary_df = pd.DataFrame(
    [summary]
)

summary_df.to_csv(
    OUTPUT_DIR / "overall_summary.csv",
    index=False
)

print("\nHISTOGRAM-MATCHED EVALUATION COMPLETE")
print("-" * 55)

for key, value in summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

print("\nResults saved to:")
print(OUTPUT_DIR)
