"""
Demo adapters for use when ENABLE_INFERENCE=false.
Return realistic mock predictions without loading any model weights.
"""
import numpy as np

from app.ml.interfaces.segmentation_interface import SegmentationAdapter
from app.ml.interfaces.classification_interface import ClassificationAdapter


class DemoSegmentationAdapter(SegmentationAdapter):
    """Returns plausible probability maps without loading any real model."""

    def load(self, checkpoint_path: str = "", device: str = "cpu") -> None:
        # No-op — demo adapter needs no weights
        pass

    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Return a sparse probability map that mimics real oil-spill segmentation output.
        Uses structured noise to look realistic rather than pure random values.
        """
        # Determine spatial dimensions
        if image.ndim == 2:
            h, w = image.shape
        elif image.ndim == 3:
            if image.shape[0] in (1, 2, 3):  # (C, H, W)
                h, w = image.shape[1], image.shape[2]
            else:  # (H, W, C)
                h, w = image.shape[0], image.shape[1]
        else:
            h, w = 512, 512

        rng = np.random.default_rng(42)
        base = rng.uniform(0.0, 0.05, (h, w)).astype(np.float32)

        # Simulate a few oil-like blob regions (sparse, ~3-8 % of pixels)
        num_blobs = rng.integers(2, 6)
        for _ in range(num_blobs):
            cx = rng.integers(w // 6, 5 * w // 6)
            cy = rng.integers(h // 6, 5 * h // 6)
            radius_x = rng.integers(w // 20, w // 7)
            radius_y = rng.integers(h // 20, h // 7)
            yy, xx = np.ogrid[:h, :w]
            ellipse = ((xx - cx) / radius_x) ** 2 + ((yy - cy) / radius_y) ** 2
            mask = (ellipse < 1.0).astype(np.float32)
            # Gradient falloff towards edges of blob
            strength = rng.uniform(0.5, 0.9)
            blob = strength * np.clip(1.0 - ellipse, 0, 1) * mask
            base = np.maximum(base, blob)

        return np.clip(base, 0.0, 1.0)

    def get_metadata(self) -> dict:
        return {
            "model": "demo",
            "mode": "demonstration",
            "description": "Synthetic probability map — no real model loaded",
        }

    @property
    def is_loaded(self) -> bool:
        return True


class DemoClassificationAdapter(ClassificationAdapter):
    """Returns fixed demo classification result."""

    _FEATURES = [
        "area_pixels",
        "width_pixels",
        "height_pixels",
        "aspect_ratio",
        "perimeter_pixels",
        "compactness",
        "touches_edge",
        "relative_dark_contrast",
        "relative_std",
        "relative_p10",
        "relative_p90",
        "coefficient_variation",
    ]

    def load(self, model_path: str = "") -> None:
        pass

    def predict(self, features: dict) -> dict:
        return {
            "label": 1,
            "probability": 0.73,
            "class_name": "Oil-like",
            "mode": "demonstration",
        }

    def get_feature_names(self) -> list[str]:
        return self._FEATURES

    def get_metadata(self) -> dict:
        return {
            "model": "demo",
            "mode": "demonstration",
            "description": "Fixed demo classification — no real model loaded",
        }
