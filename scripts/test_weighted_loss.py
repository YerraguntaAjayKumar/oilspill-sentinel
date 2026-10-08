import sys
from pathlib import Path

import torch


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from src.losses import BCEDiceLoss


# ============================================================
# SETTINGS
# ============================================================

POS_WEIGHT = 39.5512

torch.manual_seed(42)


# ============================================================
# CREATE SAMPLE DATA
# ============================================================

logits = torch.randn(
    2,
    1,
    512,
    512
)

targets = torch.randint(
    0,
    2,
    (
        2,
        1,
        512,
        512
    )
).float()


# ============================================================
# UNWEIGHTED LOSS
# ============================================================

normal_loss = BCEDiceLoss()

normal_total, normal_bce, normal_dice = (
    normal_loss(
        logits,
        targets
    )
)


# ============================================================
# WEIGHTED LOSS
# ============================================================

weighted_loss = BCEDiceLoss(
    pos_weight=POS_WEIGHT
)

weighted_total, weighted_bce, weighted_dice = (
    weighted_loss(
        logits,
        targets
    )
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("=" * 70)
print("WEIGHTED LOSS TEST")
print("=" * 70)

print()
print(f"Positive weight: {POS_WEIGHT}")

print()
print("UNWEIGHTED BCE + DICE")
print(
    f"BCE Loss:   {normal_bce.item():.6f}"
)
print(
    f"Dice Loss:  {normal_dice.item():.6f}"
)
print(
    f"Total Loss: {normal_total.item():.6f}"
)

print()
print("WEIGHTED BCE + DICE")
print(
    f"BCE Loss:   {weighted_bce.item():.6f}"
)
print(
    f"Dice Loss:  {weighted_dice.item():.6f}"
)
print(
    f"Total Loss: {weighted_total.item():.6f}"
)

print()
print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)