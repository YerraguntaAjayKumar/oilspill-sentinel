"""
Adapter for oil_spill_random_forest.joblib.

The joblib file contains a dict:
{
    "model": RandomForestClassifier,
    "features": list[str],
    "class_names": {0: "Look-alike", 1: "Oil-like"},
    "probability_threshold": float,
    "training_records": int,
    "model_type": str,
}
"""
import logging
from typing import Optional

import numpy as np

from app.ml.interfaces.classification_interface import ClassificationAdapter

logger = logging.getLogger(__name__)

try:
    import joblib
    _JOBLIB_AVAILABLE = True
except ImportError:
    _JOBLIB_AVAILABLE = False
    logger.warning("joblib not installed — RandomForestAdapter will not work")


class RandomForestAdapter(ClassificationAdapter):
    """Adapter for the oil_spill_random_forest.joblib classifier."""

    def __init__(self) -> None:
        self._model = None
        self._features: list[str] = []
        self._class_names: dict = {0: "Look-alike", 1: "Oil-like"}
        self._threshold: float = 0.5

    def load(self, model_path: str) -> None:
        if not _JOBLIB_AVAILABLE:
            logger.error("Cannot load RandomForest — joblib not installed")
            return
        try:
            package = joblib.load(model_path)
            self._model = package["model"]
            self._features = package["features"]
            self._class_names = package.get("class_names", {0: "Look-alike", 1: "Oil-like"})
            self._threshold = package.get("probability_threshold", 0.5)
            logger.info(
                "RandomForest loaded from %s — %d features, threshold=%.2f",
                model_path,
                len(self._features),
                self._threshold,
            )
        except Exception as exc:
            logger.error("Failed to load RandomForest: %s", exc)
            self._model = None

    def predict(self, features: dict) -> dict:
        if self._model is None:
            raise RuntimeError("RandomForest model is not loaded")

        # Build feature vector in the correct order
        try:
            vector = np.array(
                [features.get(name, 0.0) for name in self._features],
                dtype=np.float32,
            ).reshape(1, -1)
        except Exception as exc:
            raise ValueError(f"Cannot build feature vector: {exc}") from exc

        try:
            proba = self._model.predict_proba(vector)[0]  # shape (n_classes,)
            # class_1 is "Oil-like"
            oil_prob = float(proba[1]) if len(proba) > 1 else float(proba[0])
            label = 1 if oil_prob >= self._threshold else 0
            class_name = self._class_names.get(label, str(label))
            return {
                "label": label,
                "probability": oil_prob,
                "class_name": class_name,
                "threshold_used": self._threshold,
                "all_probabilities": proba.tolist(),
            }
        except Exception as exc:
            raise RuntimeError(f"RandomForest prediction failed: {exc}") from exc

    def get_feature_names(self) -> list[str]:
        return list(self._features)

    def get_metadata(self) -> dict:
        return {
            "model": "RandomForestClassifier",
            "checkpoint": "oil_spill_random_forest.joblib",
            "features": self._features,
            "class_names": self._class_names,
            "probability_threshold": self._threshold,
        }
