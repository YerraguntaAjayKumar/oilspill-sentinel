from abc import ABC, abstractmethod
import numpy as np


class SegmentationAdapter(ABC):
    """Abstract base class for segmentation model adapters."""

    @abstractmethod
    def load(self, checkpoint_path: str, device: str = "cpu") -> None:
        """Load model weights from checkpoint_path."""
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Run inference on image.

        Args:
            image: Input array, shape (H, W) or (H, W, C) or (C, H, W).

        Returns:
            Probability map [0, 1], same spatial size as input (H, W).
        """
        pass

    @abstractmethod
    def get_metadata(self) -> dict:
        """Return dict describing the model (name, version, architecture, …)."""
        pass

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True when model weights are ready for inference."""
        pass
