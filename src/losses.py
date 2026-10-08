import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.view(
            probabilities.size(0),
            -1
        )

        targets = targets.view(
            targets.size(0),
            -1
        )

        intersection = (
            probabilities * targets
        ).sum(dim=1)

        dice = (
            2 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
            + self.smooth
        )

        dice_loss = 1 - dice

        return dice_loss.mean()


class BCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight=1.0,
        dice_weight=1.0,
        pos_weight=None
    ):
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

        # ----------------------------------------------------
        # Optional positive-class weighting
        # ----------------------------------------------------

        if pos_weight is not None:

            self.register_buffer(
                "pos_weight",
                torch.tensor(
                    [pos_weight],
                    dtype=torch.float32
                )
            )

        else:

            self.pos_weight = None

        # BCEWithLogitsLoss expects logits directly.
        # Do NOT apply sigmoid before this loss.

        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=self.pos_weight
        )

        self.dice = DiceLoss()

    def forward(self, logits, targets):

        bce_loss = self.bce(
            logits,
            targets
        )

        dice_loss = self.dice(
            logits,
            targets
        )

        total_loss = (
            self.bce_weight * bce_loss
            +
            self.dice_weight * dice_loss
        )

        return (
            total_loss,
            bce_loss,
            dice_loss
        )