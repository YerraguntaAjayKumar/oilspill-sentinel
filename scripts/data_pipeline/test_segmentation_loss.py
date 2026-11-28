from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from torch.utils.data import DataLoader

from src.data_pipeline.patch_dataset import SARPatchDataset
from src.data_pipeline.losses import MaskedBCEDiceLoss


def main():

    print("=" * 75)
    print("MASKED BCE + DICE LOSS TEST")
    print("=" * 75)

    torch.manual_seed(42)

    device = torch.device("cpu")

    # --------------------------------------------------
    # Initialize actual training dataset
    # --------------------------------------------------

    dataset = SARPatchDataset(
        project_root=PROJECT_ROOT,
        split="train",
        cache_size=2,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    images = batch["image"].to(device)
    targets = batch["mask"].to(device)
    valid_mask = batch["valid_mask"].to(device)

    print("\nREAL DATASET BATCH")

    print("Images:", images.shape)
    print("Targets:", targets.shape)
    print("Validity:", valid_mask.shape)

    # --------------------------------------------------
    # Simulate model logits
    # --------------------------------------------------

    logits = torch.randn(
        targets.shape,
        dtype=torch.float32,
        requires_grad=True,
    )

    criterion = MaskedBCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5,
    )

    # --------------------------------------------------
    # Calculate loss
    # --------------------------------------------------

    losses = criterion(
        logits,
        targets,
        valid_mask,
        return_components=True,
    )

    print("\nREAL BATCH LOSS")

    for name, value in losses.items():
        print(f"{name.upper():10s}: {value.item():.6f}")

    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["bce"])
    assert torch.isfinite(losses["dice"])

    # --------------------------------------------------
    # Backpropagation test
    # --------------------------------------------------

    losses["total"].backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    print("\nGradient calculation: PASSED")

    # --------------------------------------------------
    # Test empty ground-truth mask
    # --------------------------------------------------

    print("\nEMPTY TARGET TEST")

    empty_targets = torch.zeros_like(targets)

    empty_logits = torch.randn_like(
        targets,
        requires_grad=True,
    )

    empty_losses = criterion(
        empty_logits,
        empty_targets,
        valid_mask,
        return_components=True,
    )

    print("Empty target BCE:", empty_losses["bce"].item())
    print("Empty target Dice:", empty_losses["dice"].item())

    assert torch.isfinite(empty_losses["total"])

    empty_losses["total"].backward()

    assert empty_logits.grad is not None

    print("Empty target test: PASSED")

    # --------------------------------------------------
    # Test all-invalid batch
    # --------------------------------------------------

    print("\nALL-INVALID PIXELS TEST")

    invalid_mask = torch.zeros_like(
        valid_mask,
        dtype=torch.bool,
    )

    invalid_logits = torch.randn_like(
        targets,
        requires_grad=True,
    )

    invalid_losses = criterion(
        invalid_logits,
        targets,
        invalid_mask,
        return_components=True,
    )

    print("Total loss:", invalid_losses["total"].item())

    assert invalid_losses["total"].item() == 0.0

    invalid_losses["total"].backward()

    assert invalid_logits.grad is not None
    assert torch.all(invalid_logits.grad == 0)

    print("All-invalid test: PASSED")

    # --------------------------------------------------
    # Test invalid pixels do not affect the loss
    # --------------------------------------------------

    print("\nINVALID PIXEL EXCLUSION TEST")

    logits_a = torch.randn_like(targets)
    logits_b = logits_a.clone()

    invalid_positions = ~valid_mask

    logits_b[invalid_positions] = 1000.0

    loss_a = criterion(
        logits_a,
        targets,
        valid_mask,
    )

    loss_b = criterion(
        logits_b,
        targets,
        valid_mask,
    )

    print("Original loss:", loss_a.item())
    print("Modified invalid-pixel loss:", loss_b.item())

    assert torch.allclose(
        loss_a,
        loss_b,
        atol=1e-6,
    )

    print("Invalid pixel exclusion: PASSED")

    # --------------------------------------------------
    # Final result
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("ALL LOSS TESTS PASSED")
    print("=" * 75)


if __name__ == "__main__":
    main()