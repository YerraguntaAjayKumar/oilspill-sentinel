import numpy as np
import pandas as pd

source = r"results\rf_dataset\hard_negative_features_v2.csv"
output = r"results\rf_dataset\hard_negative_features_v3.csv"

df = pd.read_csv(source)

# Avoid division by zero or nearly zero local background variation.
# Use a floor based on the dataset's positive background-std values.
positive_std = df.loc[df["background_std"] > 0, "background_std"]

if positive_std.empty:
    raise ValueError("No positive background standard deviations found.")

std_floor = max(float(positive_std.quantile(0.05)), 1e-6)
scale = df["background_std"].clip(lower=std_floor)

df["relative_dark_contrast"] = (
    df["background_mean"] - df["sar_mean"]
) / scale

df["relative_std"] = df["sar_std"] / scale

df["relative_p10"] = (
    df["background_mean"] - df["sar_p10"]
) / scale

df["relative_p90"] = (
    df["background_mean"] - df["sar_p90"]
) / scale

# Replace any non-finite values defensively.
relative_cols = [
    "relative_dark_contrast",
    "relative_std",
    "relative_p10",
    "relative_p90",
    "coefficient_variation"
]

df[relative_cols] = df[relative_cols].replace(
    [np.inf, -np.inf], np.nan
)

print("Background std floor:", round(std_floor, 4))
print()
print(df[relative_cols].describe().round(4).to_string())
print()
print("Non-finite/missing feature values:")
print(df[relative_cols].isna().sum().to_string())

df.to_csv(output, index=False)
print()
print("Saved:", output)
print("Regions:", len(df))
