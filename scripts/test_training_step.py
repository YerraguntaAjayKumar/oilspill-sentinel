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


print("=" * 70)
print("REAL DATA + U-NET + LOSS TEST")
print("=" * 70)


# ---------------------------------------------------------
# Device
# ---------------------------------------------------------

device = torch.device("cpu")

print()
print("Device:")
print(device)


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------

train_dataset = OilSpillDataset(
    image_dir="data/processed/patches/train/images",
    mask_dir="data/processed/patches/train/masks",
    augment=True
)


# ---------------------------------------------------------
# DataLoader
# ---------------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)


# ---------------------------------------------------------
# Get one real batch
# ---------------------------------------------------------

images, masks = next(iter(train_loader))

images = images.to(device)
masks = masks.to(device)


print()
print("REAL BATCH")
print("-" * 70)

print("Images shape:")
print(images.shape)

print("Masks shape:")
print(masks.shape)

print("Images dtype:")
print(images.dtype)

print("Masks dtype:")
print(masks.dtype)

print("Mask unique values:")
print(torch.unique(masks))


# ---------------------------------------------------------
# Create U-Net
# ---------------------------------------------------------

model = UNet().to(device)

print()
print("U-NET")
print("-" * 70)

print("Model created successfully.")


# ---------------------------------------------------------
# Forward pass
# ---------------------------------------------------------

with torch.no_grad():
    logits = model(images)


print()
print("MODEL OUTPUT")
print("-" * 70)

print("Logits shape:")
print(logits.shape)

print("Logits dtype:")
print(logits.dtype)

print("Logits minimum:")
print(logits.min().item())

print("Logits maximum:")
print(logits.max().item())

print("Logits mean:")
print(logits.mean().item())


# ---------------------------------------------------------
# Loss
# ---------------------------------------------------------

loss_function = BCEDiceLoss()

with torch.no_grad():
    total_loss, bce_loss, dice_loss = loss_function(
        logits,
        masks
    )


print()
print("LOSS")
print("-" * 70)

print("BCE Loss:")
print(bce_loss.item())

print("Dice Loss:")
print(dice_loss.item())

print("Total Loss:")
print(total_loss.item())


# ---------------------------------------------------------
# Test sigmoid probabilities
# ---------------------------------------------------------

with torch.no_grad():
    probabilities = torch.sigmoid(logits)


print()
print("SIGMOID PROBABILITIES")
print("-" * 70)

print("Minimum:")
print(probabilities.min().item())

print("Maximum:")
print(probabilities.max().item())

print("Mean:")
print(probabilities.mean().item())


# ---------------------------------------------------------
# Final
# ---------------------------------------------------------

print()
print("=" * 70)
print("REAL DATA + U-NET + LOSS TEST COMPLETE")
print("=" * 70)