from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "patches" / "val" / "images"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "tiff_to_png_experiment"
    / "percentile_1_99"
)

LOWER_PERCENTILE = 1.0
UPPER_PERCENTILE = 99.0


def convert_image(input_path, output_path):
    image = tifffile.imread(input_path).astype(np.float32)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a single-band image: {input_path.name}, "
            f"got shape {image.shape}"
        )

    if not np.isfinite(image).all():
        raise ValueError(
            f"Image contains non-finite values: {input_path.name}"
        )

    low = float(np.percentile(image, LOWER_PERCENTILE))
    high = float(np.percentile(image, UPPER_PERCENTILE))

    if high <= low:
        raise ValueError(
            f"Invalid intensity range in {input_path.name}: "
            f"{low} to {high}"
        )

    scaled = (image - low) / (high - low)
    scaled = np.clip(scaled, 0.0, 1.0)

    png = np.round(scaled * 255.0).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(png, mode="L").save(output_path)

    return image, png, low, high


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Validation TIFF directory not found: {INPUT_DIR}"
        )

    files = sorted(INPUT_DIR.glob("*.tif"))

    if not files:
        raise RuntimeError(f"No TIFF images found in {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TIFF TO PNG PREPROCESSING EXPERIMENT")
    print("=" * 70)
    print("Method: per-image percentile scaling")
    print(f"Lower percentile: {LOWER_PERCENTILE}")
    print(f"Upper percentile: {UPPER_PERCENTILE}")
    print(f"Input images: {len(files)}")
    print(f"Output directory: {OUTPUT_DIR}")

    for index, input_path in enumerate(files, start=1):
        output_path = OUTPUT_DIR / f"{input_path.stem}.png"

        image, png, low, high = convert_image(
            input_path,
            output_path
        )

        print(
            f"[{index}/{len(files)}] {input_path.name} | "
            f"TIFF range={image.min():.3f}..{image.max():.3f} | "
            f"P1={low:.3f} | P99={high:.3f} | "
            f"PNG range={png.min()}..{png.max()} | "
            f"PNG mean={png.mean():.2f}"
        )

    print("\nConversion completed.")
    print("Original TIFF images and masks were not modified.")
    print("No model weights were loaded or modified.")


if __name__ == "__main__":
    main()
