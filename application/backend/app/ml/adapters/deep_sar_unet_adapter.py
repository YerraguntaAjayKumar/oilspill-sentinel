"""
Adapter for unet_deep_sar_sentinel_best.pth.

The UNet architecture is defined INLINE here (copied from src/deep_sar_unet.py)
so this adapter has no dependency on src/ at all.

Input:  single-channel PNG, normalized by dividing by 255.
Output: sigmoid probability map, same spatial size as input.
"""
import logging
from typing import Optional

import numpy as np

from app.ml.interfaces.segmentation_interface import SegmentationAdapter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# UNet architecture — copied inline from src/deep_sar_unet.py
# DO NOT import from src/; keep this adapter self-contained.
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn

    class DoubleConv(nn.Module):
        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.conv(x)

    class UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = DoubleConv(1, 32)
            self.enc2 = DoubleConv(32, 64)
            self.enc3 = DoubleConv(64, 128)
            self.enc4 = DoubleConv(128, 256)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = DoubleConv(256, 512)
            self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
            self.dec4 = DoubleConv(512, 256)
            self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec3 = DoubleConv(256, 128)
            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = DoubleConv(128, 64)
            self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = DoubleConv(64, 32)
            self.out = nn.Conv2d(32, 1, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            b = self.bottleneck(self.pool(e4))
            d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.out(d1)

    class ClassicDoubleConv(nn.Module):
        """Conv-ReLU-Conv-ReLU block (no BatchNorm) used by the baseline/weighted U-Nets."""

        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class ClassicUNet(nn.Module):
        """3-level U-Net (base 16 channels) used by the baseline / weighted checkpoints."""

        def __init__(self, base: int = 16) -> None:
            super().__init__()
            c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
            self.enc1 = ClassicDoubleConv(1, c1)
            self.enc2 = ClassicDoubleConv(c1, c2)
            self.enc3 = ClassicDoubleConv(c2, c3)
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = ClassicDoubleConv(c3, c4)
            self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
            self.dec3 = ClassicDoubleConv(c3 * 2, c3)
            self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
            self.dec2 = ClassicDoubleConv(c2 * 2, c2)
            self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
            self.dec1 = ClassicDoubleConv(c1 * 2, c1)
            self.output = nn.Conv2d(c1, 1, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            b = self.bottleneck(self.pool(e3))
            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.output(d1)

    def build_unet_for_state_dict(state: dict):
        """Select the matching U-Net family from a checkpoint's parameter names."""
        keys = list(state.keys())
        if any(k.startswith("enc1.block.") for k in keys):
            base = int(state["enc1.block.0.weight"].shape[0])
            return ClassicUNet(base=base)
        return UNet()

    _TORCH_AVAILABLE = True

except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("torch not installed — DeepSARUNetAdapter will not perform real inference")


class DeepSARUNetAdapter(SegmentationAdapter):
    """
    Adapter for unet_deep_sar_sentinel_best.pth.

    - Input: single-channel (1-ch) numpy array, uint8 or float.
    - Preprocessing: divide by 255 to normalise to [0, 1].
    - Output: sigmoid probability map, same spatial size.
    """

    def __init__(self) -> None:
        self._model: Optional[object] = None
        self._device: str = "cpu"

    def load(self, checkpoint_path: str, device: str = "cpu") -> None:
        if not _TORCH_AVAILABLE:
            logger.warning("Cannot load DeepSARUNet — torch is not installed")
            return
        try:
            import torch
            self._device = device
            state = torch.load(checkpoint_path, map_location=device)
            # Support both raw state_dict and wrapped checkpoints
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            elif isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model = build_unet_for_state_dict(state)
            model.load_state_dict(state)
            model.to(device)
            model.eval()
            self._model = model
            logger.info("U-Net loaded from %s on %s (%s)", checkpoint_path, device, type(model).__name__)
        except Exception as exc:
            logger.error("Failed to load DeepSARUNet: %s", exc)
            self._model = None

    def predict(self, image: np.ndarray) -> np.ndarray:
        if not _TORCH_AVAILABLE or self._model is None:
            raise RuntimeError("DeepSARUNet is not loaded — ensure ENABLE_INFERENCE=true and torch is installed")

        # Accept (H, W), (H, W, 1), or (1, H, W)
        if image.ndim == 2:
            arr = image.astype(np.float32)
        elif image.ndim == 3 and image.shape[-1] == 1:
            arr = image[:, :, 0].astype(np.float32)
        elif image.ndim == 3 and image.shape[0] == 1:
            arr = image[0].astype(np.float32)
        else:
            # Take first channel
            arr = image[..., 0].astype(np.float32) if image.ndim == 3 else image.astype(np.float32)

        # Normalise to [0, 1]. The preprocessing profile (deep_sar_png_v1)
        # already applies divide_255, so only rescale raw 0-255 inputs here to
        # avoid double-normalising an already-scaled array.
        if arr.max() > 1.0:
            arr = arr / 255.0

        if max(arr.shape) <= 1024:
            return self._predict_patch(arr)

        # Inference memory stays bounded even when the original scene is large.
        tile_size, context = 512, 64
        height, width = arr.shape
        result = np.empty_like(arr)
        for y in range(0, height, tile_size):
            top, bottom = max(0, y - context), min(height, y + tile_size + context)
            rows = min(tile_size, height - y)
            for x in range(0, width, tile_size):
                left, right = max(0, x - context), min(width, x + tile_size + context)
                columns = min(tile_size, width - x)
                patch = self._predict_patch(arr[top:bottom, left:right])
                result[y:y + rows, x:x + columns] = patch[
                    y - top:y - top + rows, x - left:x - left + columns
                ]
        return result

    def _predict_patch(self, arr: np.ndarray) -> np.ndarray:
        import torch

        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(self._device)
        height, width = arr.shape
        # Pad only the bottom and right so the original pixel grid stays aligned.
        stride = 8 if isinstance(self._model, ClassicUNet) else 16
        pad_height, pad_width = (-height) % stride, (-width) % stride
        if pad_height or pad_width:
            tensor = torch.nn.functional.pad(tensor, (0, pad_width, 0, pad_height), mode="replicate")

        with torch.no_grad():
            logits = self._model(tensor)  # (1, 1, H, W)
            probs = torch.sigmoid(logits[0, 0, :height, :width]).cpu().numpy()

        return probs.astype(np.float32)

    def get_metadata(self) -> dict:
        return {
            "model": type(self._model).__name__ if self._model is not None else "none",
            "architecture": "UNet (1-ch encoder)",
            "normalization": "divide_255",
            "input_channels": 1,
        }

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
