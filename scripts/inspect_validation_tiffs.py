import numpy as np
import tifffile
from pathlib import Path

base = Path("data/processed/patches/val")
image_dir = base / "images"
mask_dir = base / "masks"

images = sorted(image_dir.glob("*.tif"))
masks = {p.name: p for p in mask_dir.glob("*.tif")}

print("IMAGE / MASK DATA CHECK")
print("-" * 70)
print(f"Validation images: {len(images)}")
print(f"Validation masks:  {len(masks)}")

for image_path in images[:5]:
    mask_path = masks.get(image_path.name)
    if mask_path is None:
        print(f"Missing mask: {image_path.name}")
        continue

    image = tifffile.imread(image_path)
    mask = tifffile.imread(mask_path)

    values, counts = np.unique(mask, return_counts=True)

    print(f"\nFile: {image_path.name}")
    print(f"Image: shape={image.shape}, dtype={image.dtype}")
    print(f"Image range: min={np.nanmin(image)}, max={np.nanmax(image)}")
    print(f"Image mean: {np.nanmean(image):.4f}")
    print(f"Mask: shape={mask.shape}, dtype={mask.dtype}")
    print(f"Mask pixel values/counts: {dict(zip(values.tolist(), counts.tolist()))}")
