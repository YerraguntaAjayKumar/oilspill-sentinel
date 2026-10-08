import os
import sys
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

# --------------------------------------------------
# Allow importing from src/
# --------------------------------------------------

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "src"
    )
)

from deep_sar_unet import UNet


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "deep_sar",
    "images"
)

MASK_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "deep_sar",
    "masks"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "unet_deep_sar_sentinel_best.pth"
)

RESULT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_sar_predictions"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# --------------------------------------------------
# Settings
# --------------------------------------------------

THRESHOLD = 0.60
DEVICE = torch.device("cpu")


# --------------------------------------------------
# Load model
# --------------------------------------------------

print("Loading model...")

model = UNet()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")
print("Device:", DEVICE)
print("Threshold:", THRESHOLD)


# --------------------------------------------------
# Find Sentinel-1 images
# --------------------------------------------------

files = sorted([
    f
    for f in os.listdir(IMAGE_DIR)
    if f.startswith("sentinel_")
    and f.endswith(".png")
])

print("\nSentinel-1 images found:", len(files))


# --------------------------------------------------
# Process every image
# --------------------------------------------------

for index, filename in enumerate(files, start=1):

    print(
        f"\n[{index}/{len(files)}] Processing: {filename}"
    )

    image_path = os.path.join(
        IMAGE_DIR,
        filename
    )

    mask_path = os.path.join(
        MASK_DIR,
        filename
    )

    # --------------------------------------------------
    # Read SAR image
    # --------------------------------------------------

    image = np.array(
        Image.open(image_path)
    )

    if image.ndim == 3:
        image = image[:, :, 0]

    image = image.astype(
        np.float32
    )

    # Same normalization used during training
    if image.max() > 1:
        image = image / 255.0

    image_tensor = torch.tensor(
        image
    ).unsqueeze(0).unsqueeze(0)


    # --------------------------------------------------
    # Run U-Net
    # --------------------------------------------------

    with torch.no_grad():

        logits = model(
            image_tensor.to(DEVICE)
        )

        probability = torch.sigmoid(
            logits
        )

        prediction = (
            probability >= THRESHOLD
        ).float()


    # --------------------------------------------------
    # Convert prediction to NumPy
    # --------------------------------------------------

    probability = (
        probability
        .squeeze()
        .cpu()
        .numpy()
    )

    prediction = (
        prediction
        .squeeze()
        .cpu()
        .numpy()
    )


    # --------------------------------------------------
    # Load ground truth
    # --------------------------------------------------

    ground_truth = np.array(
        Image.open(mask_path)
    )

    if ground_truth.ndim == 3:
        ground_truth = ground_truth[:, :, 0]

    ground_truth = (
        ground_truth >= 128
    ).astype(np.uint8)


    # --------------------------------------------------
    # Statistics
    # --------------------------------------------------

    predicted_pixels = int(
        prediction.sum()
    )

    ground_truth_pixels = int(
        ground_truth.sum()
    )

    print(
        "  Predicted oil pixels   :",
        predicted_pixels
    )

    print(
        "  Ground-truth oil pixels:",
        ground_truth_pixels
    )

    print(
        "  Probability range      :",
        f"{probability.min():.4f}"
        f" - "
        f"{probability.max():.4f}"
    )


    # --------------------------------------------------
    # Save binary prediction
    # --------------------------------------------------

    prediction_path = os.path.join(
        RESULT_DIR,
        filename.replace(
            ".png",
            "_prediction.png"
        )
    )

    Image.fromarray(
        (prediction * 255).astype(
            np.uint8
        )
    ).save(
        prediction_path
    )


    # --------------------------------------------------
    # Save comparison visualization
    # --------------------------------------------------

    visualization_path = os.path.join(
        RESULT_DIR,
        filename.replace(
            ".png",
            "_comparison.png"
        )
    )

    plt.figure(
        figsize=(12, 4)
    )

    plt.subplot(1, 3, 1)

    plt.imshow(
        image,
        cmap="gray"
    )

    plt.title(
        "Sentinel-1 SAR"
    )

    plt.axis("off")


    plt.subplot(1, 3, 2)

    plt.imshow(
        ground_truth,
        cmap="gray"
    )

    plt.title(
        "Ground Truth"
    )

    plt.axis("off")


    plt.subplot(1, 3, 3)

    plt.imshow(
        prediction,
        cmap="gray"
    )

    plt.title(
        "Prediction (0.60)"
    )

    plt.axis("off")


    plt.tight_layout()

    plt.savefig(
        visualization_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


print("\n--------------------------------")
print("All images processed successfully.")
print("--------------------------------")
print(
    "Results folder:",
    RESULT_DIR
)
