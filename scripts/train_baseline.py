import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# ---------------------------------------------------------
# Add project root to Python path
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from src.dataset import OilSpillDataset
from src.unet import UNet
from src.losses import BCEDiceLoss


# =========================================================
# CONFIGURATION
# =========================================================

BATCH_SIZE = 4

EPOCHS = 5

LEARNING_RATE = 1e-3

DEVICE = torch.device("cpu")

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = MODEL_DIR / "unet_baseline_best.pth"


# =========================================================
# START
# =========================================================

print("=" * 70)
print("OIL SPILL U-NET BASELINE TRAINING")
print("=" * 70)

print()
print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)


# =========================================================
# DATASETS
# =========================================================

train_dataset = OilSpillDataset(
    image_dir="data/processed/patches/train/images",
    mask_dir="data/processed/patches/train/masks",
    augment=True
)

val_dataset = OilSpillDataset(
    image_dir="data/processed/patches/val/images",
    mask_dir="data/processed/patches/val/masks",
    augment=False
)


# =========================================================
# DATALOADERS
# =========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


print()
print("Training patches:", len(train_dataset))
print("Validation patches:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# =========================================================
# MODEL
# =========================================================

model = UNet().to(DEVICE)


# =========================================================
# LOSS
# =========================================================

loss_function = BCEDiceLoss()


# =========================================================
# OPTIMIZER
# =========================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# =========================================================
# TRAINING
# =========================================================

best_val_loss = float("inf")


for epoch in range(EPOCHS):

    print()
    print("=" * 70)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 70)

    # -----------------------------------------------------
    # TRAINING MODE
    # -----------------------------------------------------

    model.train()

    total_train_loss = 0.0

    for batch_index, (images, masks) in enumerate(train_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # Clear old gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(images)

        # Calculate loss
        loss, bce_loss, dice_loss = loss_function(
            logits,
            masks
        )

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        total_train_loss += loss.item()

        # Progress
        if (batch_index + 1) % 20 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)} "
                f"- Loss: {loss.item():.4f}"
            )

    average_train_loss = (
        total_train_loss / len(train_loader)
    )


    # -----------------------------------------------------
    # VALIDATION MODE
    # -----------------------------------------------------

    model.eval()

    total_val_loss = 0.0

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(images)

            loss, bce_loss, dice_loss = loss_function(
                logits,
                masks
            )

            total_val_loss += loss.item()


    average_val_loss = (
        total_val_loss / len(val_loader)
    )


    # -----------------------------------------------------
    # PRINT EPOCH RESULTS
    # -----------------------------------------------------

    print()
    print("EPOCH RESULTS")
    print("-" * 70)

    print(
        f"Training Loss:   {average_train_loss:.4f}"
    )

    print(
        f"Validation Loss: {average_val_loss:.4f}"
    )


    # -----------------------------------------------------
    # SAVE BEST MODEL
    # -----------------------------------------------------

    if average_val_loss < best_val_loss:

        best_val_loss = average_val_loss

        torch.save(
            model.state_dict(),
            BEST_MODEL_PATH
        )

        print()
        print("New best model saved!")
        print(
            "Path:",
            BEST_MODEL_PATH
        )


print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print()
print("Best validation loss:")
print(best_val_loss)

print()
print("Best model:")
print(BEST_MODEL_PATH)