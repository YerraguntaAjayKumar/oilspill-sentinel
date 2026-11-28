import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deep_sar_unet import UNet

IMAGE_DIR = ROOT / "data" / "processed" / "patches" / "val" / "images"
MASK_DIR = ROOT / "data" / "processed" / "patches" / "val" / "masks"
CHECKPOINT = ROOT / "models" / "unet_deep_sar_sentinel_best.pth"
PRED_DIR = ROOT / "results" / "external_unet_evaluation" / "predicted_masks"
OUT_DIR = ROOT / "results" / "external_unet_evaluation" / "visualizations"

MEAN = -22.79381512042389
STD = 4.4449169709643614
THRESHOLD = 0.60

EXAMPLES = [
    "20200224__r02_c04.tif",
    "20200822__r00_c02.tif",
    "2018_12_07_b__r02_c03.tif",
]

def load_model(device):
    model = UNet().to(device)
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint

    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)

    for filename in EXAMPLES:
        image_path = IMAGE_DIR / filename
        mask_path = MASK_DIR / filename

        if not image_path.exists() or not mask_path.exists():
            print(f"Skipping missing pair: {filename}")
            continue

        image = tifffile.imread(image_path).astype(np.float32)
        gt = tifffile.imread(mask_path) > 0

        normalized = (image - MEAN) / STD
        tensor = torch.from_numpy(
            np.ascontiguousarray(normalized[None, None, :, :])
        ).to(device)

        with torch.inference_mode():
            probabilities = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

        pred = probabilities >= THRESHOLD

        print(f"\n{filename}")
        print(f"  Image min/max/mean: {image.min():.3f} / {image.max():.3f} / {image.mean():.3f}")
        print(f"  Normalized min/max/mean: {normalized.min():.3f} / {normalized.max():.3f} / {normalized.mean():.3f}")
        print(f"  Probability min/max/mean: {probabilities.min():.6f} / {probabilities.max():.6f} / {probabilities.mean():.6f}")
        print(f"  Probability percentiles: {np.percentile(probabilities, [1, 10, 25, 50, 75, 90, 99])}")
        print(f"  Ground-truth positive: {100 * gt.mean():.4f}%")
        print(f"  Predicted positive: {100 * pred.mean():.4f}%")

        # Robust image contrast for display only; inference uses original data.
        low, high = np.percentile(image, [2, 98])
        if high <= low:
            low, high = float(image.min()), float(image.max() + 1e-6)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        axes[0].imshow(image, cmap="gray", vmin=low, vmax=high)
        axes[0].set_title("Original SAR image")

        axes[1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Ground-truth mask")

        axes[2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(f"Prediction (threshold={THRESHOLD})")

        im = axes[3].imshow(probabilities, cmap="viridis", vmin=0, vmax=1)
        axes[3].set_title("Predicted oil probability")
        fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

        for ax in axes:
            ax.axis("off")

        fig.suptitle(filename)
        fig.tight_layout()

        output = OUT_DIR / f"{Path(filename).stem}_comparison.png"
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)

        print(f"  Saved: {output}")

    print(f"\nVisualization directory: {OUT_DIR}")

if __name__ == "__main__":
    main()
