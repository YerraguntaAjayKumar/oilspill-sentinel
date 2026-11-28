from abc import ABC, abstractmethod
import numpy as np


class ClassificationAdapter(ABC):
    """Abstract base class for classification model adapters."""

    @abstractmethod
    def load(self, model_path: str) -> None:
        """Load model from model_path."""
        pass

    @abstractmethod
    def predict(self, features: dict) -> dict:
        """
        Run prediction on feature dict.

        Returns:
            dict with keys: label (int), probability (float), class_name (str).
        """
        pass

    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Return ordered list of feature names expected by the model."""
        pass

    @abstractmethod
    def get_metadata(self) -> dict:
        """Return dict describing the model."""
        pass
