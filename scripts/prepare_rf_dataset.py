import pandas as pd
import os

oil_file = r"results\deep_sar_predictions\lookalike_features.csv"
negative_file = r"results\rf_dataset\hard_negative_features.csv"
output_file = r"results\rf_dataset\rf_training_data.csv"

oil = pd.read_csv(oil_file)
negative = pd.read_csv(negative_file)

oil["label"] = 1
oil["phenomenon_class"] = "OIL"

features = [
    "area_pixels",
    "width_pixels",
    "height_pixels",
    "aspect_ratio",
    "perimeter_pixels",
    "compactness",
    "centroid_x",
    "centroid_y",
    "touches_edge",
    "sar_mean",
    "sar_std",
    "sar_min",
    "sar_max",
    "sar_p10",
    "sar_p90",
    "background_mean",
    "background_std",
    "dark_contrast",
    "absolute_contrast",
    "coefficient_variation"
]

oil_final = oil[["image", "region_id", "phenomenon_class", "label"] + features]
negative_final = negative[["image", "region_id", "phenomenon_class", "label"] + features]

combined = pd.concat(
    [oil_final, negative_final],
    ignore_index=True
)

os.makedirs(os.path.dirname(output_file), exist_ok=True)
combined.to_csv(output_file, index=False)

print("Combined RF dataset")
print("-------------------")
print("Total regions:", len(combined))
print("Oil:", (combined["label"] == 1).sum())
print("Look-alike:", (combined["label"] == 0).sum())

print()
print("Phenomenon distribution:")
print(combined["phenomenon_class"].value_counts())

print()
print("Feature columns:", len(features))
print(features)

print()
print("Saved:", output_file)
