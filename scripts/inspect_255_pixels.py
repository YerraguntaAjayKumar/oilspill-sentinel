from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

DATASET = Path.home() / "Downloads/oilspill-detection-dataset-lfs"
OUTPUT = Path.cwd() / "results/pixel_255_inspection"
OUTPUT.mkdir(parents=True, exist_ok=True)

names = [
    "IMG_26_TILE_003",
    "IMG_20_TILE_003",
    "IMG_07_TILE_001"
]

fig, axes = plt.subplots(3, 2, figsize=(12, 15))

for i, name in enumerate(names):
    path = DATASET / "IMAGES" / "IMG-RGB" / f"{name}.png"

    image = np.asarray(Image.open(path).convert("L"))
    extreme = image == 255

    percentage = extreme.mean() * 100

    axes[i, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[i, 0].set_title(f"{name} - Original")
    axes[i, 0].axis("off")

    axes[i, 1].imshow(extreme, cmap="gray", vmin=0, vmax=1)
    axes[i, 1].set_title(f"Pixels = 255 ({percentage:.3f}%)")
    axes[i, 1].axis("off")

plt.tight_layout()

output_path = OUTPUT / "pixel_255_spatial_distribution.png"
plt.savefig(output_path, dpi=150)
plt.close()

print("Saved:", output_path)
