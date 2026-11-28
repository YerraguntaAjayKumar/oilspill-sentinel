import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, "scripts")
import evaluate_cantarell_unet as baseline

DATASET_ROOT = Path(baseline.DATASET_ROOT)

test = pd.read_csv(baseline.SPLIT_FILE)

SELECTED_IMAGES = [
    "IMG_26_TILE_001",
    "IMG_26_TILE_003",
    "IMG_07_TILE_004",
    "IMG_17_TILE_006",
    "IMG_07_TILE_001",
    "IMG_07_TILE_003",
]

PERCENTILES = [0, 10, 25, 50, 75, 90, 100]


def analyze_pixels(values):
    return {
        "count": len(values),
        "mean": np.mean(values),
        "std": np.std(values),
        "percentiles": np.percentile(values, PERCENTILES),
    }


def histogram_overlap(oil, sea):
    oil_hist = np.histogram(oil, bins=256, range=(0, 256))[0]
    sea_hist = np.histogram(sea, bins=256, range=(0, 256))[0]

    oil_hist = oil_hist / oil_hist.sum()
    sea_hist = sea_hist / sea_hist.sum()

    # 0 = no overlap, 1 = identical distributions
    return np.minimum(oil_hist, sea_hist).sum()


all_results = []

for sample_id in SELECTED_IMAGES:

    row = test.loc[test["sample_id"] == sample_id]

    if row.empty:
        raise ValueError(f"Image not found: {sample_id}")

    row = row.iloc[0]

    image = np.asarray(
        Image.open(DATASET_ROOT / row["image_path"]).convert("L"),
        dtype=np.uint8
    )

    mask = np.asarray(
        Image.open(DATASET_ROOT / row["mask_path"])
    ) > 0

    oil = image[mask].astype(np.float64)
    sea = image[~mask].astype(np.float64)

    oil_stats = analyze_pixels(oil)
    sea_stats = analyze_pixels(sea)

    overlap = histogram_overlap(oil, sea)

    print("\n" + "=" * 65)
    print(sample_id)
    print("=" * 65)

    print(f"Oil pixels: {len(oil):,}")
    print(f"Sea pixels: {len(sea):,}")

    print("\nIntensity statistics")
    print(f"{'Metric':<18}{'Oil':>12}{'Sea':>12}")

    print(
        f"{'Mean':<18}{oil_stats['mean']:>12.2f}"
        f"{sea_stats['mean']:>12.2f}"
    )
    print(
        f"{'Std deviation':<18}{oil_stats['std']:>12.2f}"
        f"{sea_stats['std']:>12.2f}"
    )

    print("\nPercentile distributions")
    print(f"{'Percentile':<18}{'Oil':>12}{'Sea':>12}")

    for i, percentile in enumerate(PERCENTILES):
        print(
            f"{percentile:<18}"
            f"{oil_stats['percentiles'][i]:>12.2f}"
            f"{sea_stats['percentiles'][i]:>12.2f}"
        )

    print(f"\nHistogram overlap: {overlap:.4f}")

    all_results.append({
        "Image": sample_id,
        "Oil_Mean": oil_stats["mean"],
        "Sea_Mean": sea_stats["mean"],
        "Oil_Std": oil_stats["std"],
        "Sea_Std": sea_stats["std"],
        "Oil_Median": oil_stats["percentiles"][3],
        "Sea_Median": sea_stats["percentiles"][3],
        "Histogram_Overlap": overlap,
    })


output_dir = (
    Path("results")
    / "cantarell_histmatch_experiment"
)

output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "oil_sea_intensity_analysis.csv"

pd.DataFrame(all_results).to_csv(output_file, index=False)

print("\n" + "=" * 65)
print("INTENSITY ANALYSIS COMPLETE")
print("Results saved to:", output_file)
