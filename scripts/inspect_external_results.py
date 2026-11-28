import pandas as pd
from pathlib import Path

path = Path("results/external_unet_evaluation/per_image_metrics.csv")
df = pd.read_csv(path)

print("TOP 5 IMAGES BY DICE")
print("-" * 70)
cols = [
    "filename", "GT_positive_percent", "Pred_positive_percent",
    "Dice", "IoU", "Precision", "Recall"
]
print(df.sort_values("Dice", ascending=False)[cols].head(5).to_string(index=False))

print("\nTOP 5 FALSE-POSITIVE-HEAVY IMAGES")
print("-" * 70)
print(
    df.sort_values("FP", ascending=False)[cols + ["FP"]]
    .head(5).to_string(index=False)
)

print("\nOIL-CONTAINING IMAGES WITH THE LOWEST DICE")
print("-" * 70)
positive = df[df["GT_positive_pixels"] > 0]
print(
    positive.sort_values("Dice", ascending=True)[cols]
    .head(5).to_string(index=False)
)
