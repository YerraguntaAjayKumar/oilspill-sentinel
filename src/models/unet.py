import torch
import torch.nn as nn
import torch.nn.functional as F


def get_group_count(channels):
    """
    Select the largest valid GroupNorm group count
    up to 8 that divides the channel count.
    """
    for groups in range(min(8, channels), 0, -1):
        if channels % groups == 0:
            return groups

    return 1


class DoubleConv(nn.Module):
    """
    Two convolution layers, each followed by
    GroupNorm and ReLU.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        groups = get_group_count(out_channels)

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    """
    Downsampling block:
    MaxPool followed by DoubleConv.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """
    Upsampling block:
    Bilinear upsampling, skip connection,
    and DoubleConv.
    """

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):
        super().__init__()

        self.conv = DoubleConv(
            in_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net for two-channel SAR oil-spill segmentation.

    Input:
        [B, 2, H, W]

    Output:
        [B, 1, H, W] raw logits
    """

    def __init__(
        self,
        in_channels=2,
        out_channels=1,
        base_channels=32
    ):
        super().__init__()

        if in_channels != 2:
            raise ValueError(
                "This baseline expects exactly 2 SAR channels."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        # Encoder
        self.inc = DoubleConv(in_channels, c1)

        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4)
        self.down4 = DownBlock(c4, c5)

        # Decoder
        self.up1 = UpBlock(c5, c4, c4)
        self.up2 = UpBlock(c4, c3, c3)
        self.up3 = UpBlock(c3, c2, c2)
        self.up4 = UpBlock(c2, c1, c1)

        # Final segmentation layer
        self.outc = nn.Conv2d(
            c1,
            out_channels,
            kernel_size=1
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input [B,C,H,W], got {x.shape}"
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, "
                f"got {x.shape[1]}"
            )

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Raw logits: no sigmoid here
        return self.outc(x)