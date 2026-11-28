import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
        smooth=1.0,
    ):

        super().__init__()

        if bce_weight < 0 or dice_weight < 0:
            raise ValueError("Loss weights cannot be negative.")

        if bce_weight + dice_weight == 0:
            raise ValueError("At least one loss weight must be positive.")

        if smooth <= 0:
            raise ValueError("Smooth must be positive.")

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits,
        targets,
        valid_mask,
        return_components=False,
    ):

        # --------------------------------------------------
        # Validate tensor dimensions
        # --------------------------------------------------

        if logits.shape != targets.shape:
            raise ValueError(
                f"Logits shape {logits.shape} "
                f"does not match target shape {targets.shape}"
            )

        if logits.shape != valid_mask.shape:
            raise ValueError(
                f"Logits shape {logits.shape} "
                f"does not match validity shape {valid_mask.shape}"
            )

        if logits.ndim != 4:
            raise ValueError(
                "Expected tensors in B x C x H x W format."
            )

        if not torch.isfinite(logits).all():
            raise ValueError("Logits contain non-finite values.")

        # --------------------------------------------------
        # Prepare tensors
        # --------------------------------------------------

        targets = targets.float()
        valid_mask = valid_mask.bool()

        if not torch.isfinite(targets).all():
            raise ValueError("Targets contain non-finite values.")

        valid_targets = targets[valid_mask]

        if not torch.all(
            (valid_targets == 0) | (valid_targets == 1)
        ):
            raise ValueError(
                "Valid target pixels must contain only 0 or 1."
            )

        # Number of valid pixels per sample.
        valid_counts = valid_mask.sum(
            dim=(1, 2, 3)
        )

        active_samples = valid_counts > 0

        if not active_samples.any():

            zero = logits.sum() * 0.0

            if return_components:
                return {
                    "total": zero,
                    "bce": zero,
                    "dice": zero,
                }

            return zero

        # --------------------------------------------------
        # 1. Masked Binary Cross-Entropy
        # --------------------------------------------------

        bce_map = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        bce_map = bce_map * valid_mask.float()

        bce_per_sample = (
            bce_map.sum(dim=(1, 2, 3))
            / valid_counts.clamp_min(1)
        )

        bce_loss = bce_per_sample[active_samples].mean()

        # --------------------------------------------------
        # 2. Masked Dice Loss
        # --------------------------------------------------

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities * valid_mask.float()

        masked_targets = targets * valid_mask.float()

        intersection = (
            probabilities * masked_targets
        ).sum(dim=(1, 2, 3))

        prediction_sum = probabilities.sum(
            dim=(1, 2, 3)
        )

        target_sum = masked_targets.sum(
            dim=(1, 2, 3)
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (
            prediction_sum
            + target_sum
            + self.smooth
        )

        dice_per_sample = 1.0 - dice_score

        dice_loss = dice_per_sample[active_samples].mean()

        # --------------------------------------------------
        # 3. Combined loss
        # --------------------------------------------------

        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

        if return_components:

            return {
                "total": total_loss,
                "bce": bce_loss,
                "dice": dice_loss,
            }

        return total_loss