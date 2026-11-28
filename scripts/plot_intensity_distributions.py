from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

PROJECT = Path.cwd()
ZIP_PATH = PROJECT / "data/raw/deep_sar/deep_sar_sample.zip"
DATASET = Path.home() / "Downloads/oilspill-detection-dataset-lfs"
OUTPUT = PROJECT / "results/intensity_distribution"
OUTPUT.mkdir(parents=True, exist_ok=True)

training = []
cantarell = []

# Load Deep-SAR training images
with zipfile.ZipFile(ZIP_PATH) as archive:
    for name in archive.namelist():
        if name.startswith("images/") and name.lower().endswith(".png"):
            image = Image.open(BytesIO(archive.read(name))).convert("L")
            training.append(np.asarray(image).ravel())

# Load Cantarell test images
df = pd.read_csv(DATASET / "splits/test.csv")

for _, row in df.iterrows():
    path = DATASET / row["image_path"]
    image = Image.open(path).convert("L")
    cantarell.append(np.asarray(image).ravel())

training = np.concatenate(training)
cantarell = np.concatenate(cantarell)

# Histogram comparison
plt.figure(figsize=(11, 6))
plt.hist(training, bins=50, density=True, alpha=0.6,
         label="Deep-SAR Training")
plt.hist(cantarell, bins=50, density=True, alpha=0.6,
         label="Cantarell Test")

plt.title("Pixel Intensity Distribution Comparison")
plt.xlabel("Pixel Intensity (0-255)")
plt.ylabel("Density")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

histogram_path = OUTPUT / "overall_histogram.png"
plt.savefig(histogram_path, dpi=150)
plt.close()

print("Saved:", histogram_path)

# Cumulative distribution comparison
plt.figure(figsize=(11, 6))

for pixels, label in [
    (training, "Deep-SAR Training"),
    (cantarell, "Cantarell Test")
]:
    sorted_pixels = np.sort(pixels)
    y = np.arange(1, len(sorted_pixels) + 1) / len(sorted_pixels)
    plt.plot(sorted_pixels, y, label=label)

plt.title("Cumulative Pixel Intensity Distribution")
plt.xlabel("Pixel Intensity (0-255)")
plt.ylabel("Cumulative Proportion")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

cdf_path = OUTPUT / "cumulative_distribution.png"
plt.savefig(cdf_path, dpi=150)
plt.close()

print("Saved:", cdf_path)
print("\nHistogram generation completed.")
