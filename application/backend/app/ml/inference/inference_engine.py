import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np

from app.core.config import Settings
from app.ml.adapters.demo_adapter import DemoClassificationAdapter, DemoSegmentationAdapter
from app.ml.interfaces.classification_interface import ClassificationAdapter
from app.ml.interfaces.segmentation_interface import SegmentationAdapter

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Manages model adapters and coordinates segmentation and classification."""

    def __init__(self, settings: Optional[Settings] = None):
        self._settings = settings or Settings()
        self._segmentation_adapters: Dict[str, SegmentationAdapter] = {}
        self._classification_adapters: Dict[str, ClassificationAdapter] = {}

    def get_segmentation_adapter(self, model_id: str, checkpoint_filename: Optional[str] = None) -> SegmentationAdapter:
        if model_id in self._segmentation_adapters:
            return self._segmentation_adapters[model_id]

        if not self._settings.ENABLE_INFERENCE:
            logger.info("Live inference disabled, using DemoSegmentationAdapter for %s", model_id)
            adapter = DemoSegmentationAdapter()
            self._segmentation_adapters[model_id] = adapter
            return adapter

        try:
            from app.ml.adapters.deep_sar_unet_adapter import DeepSARUNetAdapter

            checkpoint_path = None
            if checkpoint_filename:
                checkpoint_path = str(self._settings.models_dir / checkpoint_filename)

            adapter = DeepSARUNetAdapter()
            if checkpoint_path and Path(checkpoint_path).exists():
                adapter.load(checkpoint_path)
                if not adapter.is_loaded:
                    logger.warning("Checkpoint %s could not be loaded, falling back to Demo adapter", checkpoint_path)
                    adapter = DemoSegmentationAdapter()
            else:
                logger.warning("Checkpoint %s not found, falling back to Demo adapter", checkpoint_path)
                adapter = DemoSegmentationAdapter()

            self._segmentation_adapters[model_id] = adapter
            return adapter
        except Exception as exc:
            logger.warning("Failed to initialize DeepSARUNetAdapter (%s), using Demo adapter: %s", model_id, exc)
            adapter = DemoSegmentationAdapter()
            self._segmentation_adapters[model_id] = adapter
            return adapter

    def get_classification_adapter(self, model_id: str, checkpoint_filename: Optional[str] = None) -> ClassificationAdapter:
        if model_id in self._classification_adapters:
            return self._classification_adapters[model_id]

        if not self._settings.ENABLE_INFERENCE:
            logger.info("Live inference disabled, using DemoClassificationAdapter for %s", model_id)
            adapter = DemoClassificationAdapter()
            self._classification_adapters[model_id] = adapter
            return adapter

        try:
            from app.ml.adapters.random_forest_adapter import RandomForestAdapter

            checkpoint_path = None
            if checkpoint_filename:
                checkpoint_path = str(self._settings.models_dir / checkpoint_filename)

            adapter = RandomForestAdapter()
            if checkpoint_path and Path(checkpoint_path).exists():
                adapter.load(checkpoint_path)
            else:
                logger.warning("RF model %s not found, falling back to Demo adapter", checkpoint_path)
                adapter = DemoClassificationAdapter()

            self._classification_adapters[model_id] = adapter
            return adapter
        except Exception as exc:
            logger.warning("Failed to initialize RandomForestAdapter (%s), using Demo adapter: %s", model_id, exc)
            adapter = DemoClassificationAdapter()
            self._classification_adapters[model_id] = adapter
            return adapter

    def run_segmentation(
        self,
        model_id: str,
        image: np.ndarray,
        threshold: float = 0.6,
        checkpoint_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        adapter = self.get_segmentation_adapter(model_id, checkpoint_filename)

        prob_map = adapter.predict(image)
        binary_mask = (prob_map >= threshold).astype(np.uint8)

        oil_pixel_count = int(np.sum(binary_mask))
        total_pixels = int(image.shape[0] * image.shape[1]) if image.ndim >= 2 else 1
        oil_pixel_percentage = round((oil_pixel_count / max(total_pixels, 1)) * 100.0, 2)

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        return {
            "probability_map": prob_map,
            "binary_mask": binary_mask,
            "oil_pixel_count": oil_pixel_count,
            "total_pixel_count": total_pixels,
            "oil_pixel_percentage": oil_pixel_percentage,
            "threshold_used": threshold,
            "model_id": model_id,
            "processing_duration_ms": elapsed_ms,
            "adapter_metadata": adapter.get_metadata(),
        }

    def run_classification(
        self,
        model_id: str,
        features: Dict[str, float],
        checkpoint_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        adapter = self.get_classification_adapter(model_id, checkpoint_filename)
        return adapter.predict(features)


inference_engine = InferenceEngine()
