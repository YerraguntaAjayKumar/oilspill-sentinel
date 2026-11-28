import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import sys

sys.path.insert(0, "scripts")
import evaluate_cantarell_unet as baseline

root = Path(baseline.DATASET_ROOT)
test = pd.read_csv(baseline.SPLIT_FILE)

prob_dir = Path("results/cantarell_unet_evaluation/probability_maps")

names = [
    "IMG_26_TILE_001",
    "IMG_26_TILE_003",
    "IMG_07_TILE_004",
    "IMG_17_TILE_006",
    "IMG_07_TILE_001",
    "IMG_07_TILE_003",
]

for name in names:
    row = test.loc[test["sample_id"] == name].iloc[0]

    mask = np.asarray(
        Image.open(root / row["mask_path"])
    ) > 0

    prob = np.load(prob_dir / f"{name}_probabilities.npy")

    oil = prob[mask]
    sea = prob[~mask]

    print(f"\n{name}")
    print("-" * 55)
    print(f"Oil pixels: {len(oil):,}")
    print(f"Sea pixels: {len(sea):,}")
    print(f"Oil mean probability: {oil.mean():.4f}")
    print(f"Sea mean probability: {sea.mean():.4f}")
    print(f"Oil median probability: {np.median(oil):.4f}")
    print(f"Sea median probability: {np.median(sea):.4f}")
    print(f"Oil P10 probability: {np.percentile(oil, 10):.4f}")
    print(f"Sea P90 probability: {np.percentile(sea, 90):.4f}")
    print(f"Oil pixels above 0.60: {100*np.mean(oil >= 0.60):.2f}%")
    print(f"Sea pixels above 0.60: {100*np.mean(sea >= 0.60):.2f}%")
