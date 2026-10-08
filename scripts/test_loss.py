import sys
from pathlib import Path

import torch


# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import DiceLoss, BCEDiceLoss


print("=" * 70)
print("LOSS FUNCTION TEST")
print("=" * 70)


# ---------------------------------------------------------
# Create fake model output
# ---------------------------------------------------------

logits = torch.randn(4, 1, 512, 512)

# Create fake binary masks
targets = torch.randint(
    0,
    2,
    (4, 1, 512, 512)
).float()


print()
print("Logits shape:")
print(logits.shape)

print()
print("Target shape:")
print(targets.shape)

print()
print("Target unique values:")
print(torch.unique(targets))


# ---------------------------------------------------------
# Test Dice Loss
# ---------------------------------------------------------

dice_loss_fn = DiceLoss()

dice_loss = dice_loss_fn(
    logits,
    targets
)


print()
print("Dice Loss:")
print(dice_loss.item())


# ---------------------------------------------------------
# Test combined loss
# ---------------------------------------------------------

combined_loss_fn = BCEDiceLoss()

total_loss, bce_loss, dice_loss = combined_loss_fn(
    logits,
    targets
)


print()
print("BCE Loss:")
print(bce_loss.item())

print()
print("Dice Loss:")
print(dice_loss.item())

print()
print("Total Loss:")
print(total_loss.item())


print()
print("=" * 70)
print("LOSS TEST COMPLETE")
print("=" * 70)