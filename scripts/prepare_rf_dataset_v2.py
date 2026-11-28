
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "results" / "rf_dataset"

OIL_FILE = DATA_DIR / "oil_features_v2.csv"
NEGATIVE_FILE = DATA_DIR / "hard_negative_features_v3.csv"
OUTPUT_FILE = DATA_DIR / "rf_training_data_v2.csv"

FEATURE_COLUMNS = [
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


def main():
    oil = pd.read_csv(OIL_FILE)
    negative = pd.read_csv(NEGATIVE_FILE)

    # Verify the source files contain the metadata needed for grouped CV.
    for name, frame in [("oil", oil), ("lookalike", negative)]:
        required = FEATURE_COLUMNS + ["image"]

        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(
                f"{name} feature file is missing columns: {missing}"
            )

    # Keep image identifiers and source labels as metadata.
    # They are NOT included among the model's input features.
    oil = oil[FEATURE_COLUMNS + ["image"]].copy()
    oil["label"] = 1
    oil["source"] = "oil"
    oil["phenomenon_class"] = "oil"

    negative = negative[
        FEATURE_COLUMNS + ["image", "phenomenon_class"]
    ].copy()
    negative["label"] = 0
    negative["source"] = "lookalike"

    # Avoid accidental group collisions between the two sources.
    oil["group_id"] = "oil_" + oil["image"].astype(str)
    negative["group_id"] = (
        "lookalike_" + negative["image"].astype(str)
    )

    combined = pd.concat([oil, negative], ignore_index=True)

    # Ensure all model features are numeric and finite.
    combined[FEATURE_COLUMNS] = combined[FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )

    if combined[FEATURE_COLUMNS].isna().any().any():
        bad_columns = combined[FEATURE_COLUMNS].columns[
            combined[FEATURE_COLUMNS].isna().any()
        ].tolist()
        raise ValueError(f"Missing/non-numeric feature values: {bad_columns}")

    if not np.isfinite(
    combined[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
).all():
        raise ValueError("Infinite feature values detected.")

    # Save metadata for grouped cross-validation and later analysis.
    columns = (
        FEATURE_COLUMNS
        + ["label", "image", "source", "phenomenon_class", "group_id"]
    )
    combined[columns].to_csv(OUTPUT_FILE, index=False)

    print("Random Forest dataset prepared successfully.")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Total regions: {len(combined)}")
    print(f"Oil regions: {(combined['label'] == 1).sum()}")
    print(f"Look-alike regions: {(combined['label'] == 0).sum()}")
    print(f"Unique image groups: {combined['group_id'].nunique()}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print("Non-finite feature values: 0")
    print("\nClass distribution:")
    print(combined["label"].value_counts().sort_index())


if __name__ == "__main__":
    main()

