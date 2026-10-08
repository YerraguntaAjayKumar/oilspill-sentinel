from pathlib import Path
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import OilSpillDataset
from src.unet import UNet
from src.losses import BCEDiceLoss


# ---------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.001

POS_WEIGHT = 39.5512

# Oversampling factor for oil-containing patches
OIL_OVERSAMPLE_FACTOR = 3.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------
TRAIN_IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "train"
    / "images"
)

TRAIN_MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "train"
    / "masks"
)

VAL_IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "val"
    / "images"
)

VAL_MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "patches"
    / "val"
    / "masks"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "unet_weighted_oversampled_best.pth"
)


# ---------------------------------------------------------
# FIND OIL-CONTAINING PATCHES
# ---------------------------------------------------------
def find_oil_patches(mask_dir):
    mask_files = sorted(mask_dir.glob("*.tif"))

    oil_flags = []

    for mask_path in mask_files:
        mask = np.asarray(
            __import__("rasterio").open(mask_path).read(1)
        )

        has_oil = np.any(mask > 0)

        oil_flags.append(has_oil)

    return oil_flags


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
def main():

    print("=" * 70)
    print("OIL SPILL U-NET WEIGHTED + OVERSAMPLED TRAINING")
    print("=" * 70)

    print()
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Positive class weight: {POS_WEIGHT}")
    print(f"Oil oversampling factor: {OIL_OVERSAMPLE_FACTOR}")

    # -----------------------------------------------------
    # DATASETS
    # -----------------------------------------------------
    print()
    print("Creating datasets...")

    train_dataset = OilSpillDataset(
        TRAIN_IMAGE_DIR,
        TRAIN_MASK_DIR,
        augment=True
    )

    val_dataset = OilSpillDataset(
        VAL_IMAGE_DIR,
        VAL_MASK_DIR,
        augment=False
    )

    print()
    print(f"Training patches: {len(train_dataset)}")
    print(f"Validation patches: {len(val_dataset)}")

    # -----------------------------------------------------
    # DETERMINE WHICH TRAINING PATCHES CONTAIN OIL
    # -----------------------------------------------------
    print()
    print("Analyzing training patches for oversampling...")

    oil_flags = find_oil_patches(TRAIN_MASK_DIR)

    if len(oil_flags) != len(train_dataset):
        raise RuntimeError(
            "Number of masks does not match dataset length."
        )

    oil_count = sum(oil_flags)
    background_count = len(oil_flags) - oil_count

    print(f"Oil-containing patches: {oil_count}")
    print(f"Background-only patches: {background_count}")

    # -----------------------------------------------------
    # CREATE SAMPLING WEIGHTS
    # -----------------------------------------------------
    sample_weights = []

    for has_oil in oil_flags:

        if has_oil:
            sample_weights.append(OIL_OVERSAMPLE_FACTOR)
        else:
            sample_weights.append(1.0)

    sample_weights = torch.DoubleTensor(sample_weights)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )

    # -----------------------------------------------------
    # DATALOADERS
    # -----------------------------------------------------
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print()
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------
    print()
    print("Creating U-Net...")

    model = UNet().to(DEVICE)

    # -----------------------------------------------------
    # LOSS
    # -----------------------------------------------------
    criterion = BCEDiceLoss(
        pos_weight=POS_WEIGHT
    )

    # -----------------------------------------------------
    # OPTIMIZER
    # -----------------------------------------------------
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # -----------------------------------------------------
    # TRAINING
    # -----------------------------------------------------
    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        print()
        print("=" * 70)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 70)

        # -------------------------------------------------
        # TRAIN
        # -------------------------------------------------
        model.train()

        train_total = 0.0
        train_bce = 0.0
        train_dice = 0.0

        for batch_idx, (images, masks) in enumerate(train_loader):

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            logits = model(images)

            total_loss, bce_loss, dice_loss = criterion(
                logits,
                masks
            )

            total_loss.backward()

            optimizer.step()

            train_total += total_loss.item()
            train_bce += bce_loss.item()
            train_dice += dice_loss.item()

            if (batch_idx + 1) % 20 == 0:
                print(
                    f"Train batch {batch_idx + 1}/{len(train_loader)} "
                    f"| Loss: {total_loss.item():.4f}"
                )

        train_total /= len(train_loader)
        train_bce /= len(train_loader)
        train_dice /= len(train_loader)

        # -------------------------------------------------
        # VALIDATION
        # -------------------------------------------------
        model.eval()

        val_total = 0.0
        val_bce = 0.0
        val_dice = 0.0

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                logits = model(images)

                total_loss, bce_loss, dice_loss = criterion(
                    logits,
                    masks
                )

                val_total += total_loss.item()
                val_bce += bce_loss.item()
                val_dice += dice_loss.item()

        val_total /= len(val_loader)
        val_bce /= len(val_loader)
        val_dice /= len(val_loader)

        # -------------------------------------------------
        # PRINT RESULTS
        # -------------------------------------------------
        print()
        print(f"Train Loss: {train_total:.4f}")
        print(f"Train BCE:  {train_bce:.4f}")
        print(f"Train Dice: {train_dice:.4f}")

        print(f"Val Loss:   {val_total:.4f}")
        print(f"Val BCE:    {val_bce:.4f}")
        print(f"Val Dice:   {val_dice:.4f}")

        # -------------------------------------------------
        # SAVE BEST MODEL
        # -------------------------------------------------
        if val_total < best_val_loss:

            best_val_loss = val_total

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print()
            print("New best model saved!")

    # -----------------------------------------------------
    # COMPLETE
    # -----------------------------------------------------
    print()
    print("=" * 70)
    print("WEIGHTED + OVERSAMPLED TRAINING COMPLETE")
    print("=" * 70)

    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best model: {MODEL_PATH}")


if __name__ == "__main__":
    main()