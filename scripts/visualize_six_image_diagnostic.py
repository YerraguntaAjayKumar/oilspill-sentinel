import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_cantarell_unet as baseline

DATASET_ROOT = Path(baseline.DATASET_ROOT)

CSV_PATH = Path("results/cantarell_unet_evaluation/per_image_metrics.csv")
BASE_PROB_DIR = Path("results/cantarell_unet_evaluation/probability_maps")
MATCH_PROB_DIR = Path("results/cantarell_histmatch_experiment/probability_maps")

SELECTED_IMAGES = [
    "IMG_26_TILE_001",
    "IMG_26_TILE_003",
    "IMG_07_TILE_004",
    "IMG_17_TILE_006",
    "IMG_07_TILE_001",
    "IMG_07_TILE_003",
]

df = pd.read_csv(baseline.SPLIT_FILE)
metrics = pd.read_csv(CSV_PATH)

fig, axes = plt.subplots(
    len(SELECTED_IMAGES),
    4,
    figsize=(18, 25)
)

column_titles = [
    "Original SAR",
    "Ground Truth",
    "Baseline Probability",
    "Histogram-Matched Probability",
]

for col, title in enumerate(column_titles):
    axes[0, col].set_title(title, fontsize=13, fontweight="bold")

for row_index, sample_id in enumerate(SELECTED_IMAGES):

    record = df.loc[df["sample_id"] == sample_id]

    if record.empty:
        raise ValueError(f"Missing sample in test CSV: {sample_id}")

    record = record.iloc[0]

    image_path = DATASET_ROOT / record["image_path"]
    mask_path = DATASET_ROOT / record["mask_path"]

    original = np.asarray(
        Image.open(image_path).convert("L")
    )

    mask = np.asarray(
        Image.open(mask_path)
    ) > 0

    base_prob = np.load(
        BASE_PROB_DIR / f"{sample_id}_probabilities.npy"
    )

    matched_prob = np.load(
        MATCH_PROB_DIR / f"{sample_id}_probabilities.npy"
    )

    row_metric = metrics.loc[
        metrics["Image"] == sample_id
    ].iloc[0]

    dice = float(row_metric["Dice"])

    axes[row_index, 0].imshow(original, cmap="gray")
    axes[row_index, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[row_index, 2].imshow(base_prob, cmap="viridis", vmin=0, vmax=1)
    axes[row_index, 3].imshow(matched_prob, cmap="viridis", vmin=0, vmax=1)

    axes[row_index, 0].set_ylabel(
        f"{sample_id}\nBaseline Dice: {dice:.4f}",
        fontsize=10
    )

    for col in range(4):
        axes[row_index, col].set_xticks([])
        axes[row_index, col].set_yticks([])

plt.suptitle(
    "Cantarell Deep-SAR U-Net: Six-Image Diagnostic Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.98])

output_path = (
    PROJECT_ROOT
    / "results"
    / "cantarell_histmatch_experiment"
    / "six_image_diagnostic.png"
)

plt.savefig(output_path, dpi=160, bbox_inches="tight")
plt.close()

print("Diagnostic figure created successfully.")
print("Images compared:", len(SELECTED_IMAGES))
print("Saved to:", output_path)
