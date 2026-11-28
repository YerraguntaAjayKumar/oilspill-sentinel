import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
import numpy as np

from app.core.config import Settings

logger = logging.getLogger(__name__)


class PredictionStorage:
    """Manages saving and loading of prediction masks, probability maps,
    overlays, and candidate-region metadata."""

    def __init__(self, settings: Optional[Settings] = None):
        self._settings = settings or Settings()
        self.pred_dir = self._settings.prediction_dir_path
        self.pred_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Binary mask
    # ------------------------------------------------------------------
    def save_mask(self, analysis_id: str, mask: np.ndarray) -> str:
        filename = f"{analysis_id}_mask.png"
        filepath = self.pred_dir / filename
        mask_255 = (mask * 255).astype(np.uint8) if mask.max() <= 1 else mask.astype(np.uint8)
        Image.fromarray(mask_255).save(filepath, format="PNG")
        return filename

    def get_mask_path(self, filename: str) -> Optional[Path]:
        p = self.pred_dir / filename
        return p if p.exists() else None

    def get_mask_bytes(self, filename: str) -> Optional[bytes]:
        path = self.get_mask_path(filename)
        if not path:
            return None
        with open(path, "rb") as f:
            return f.read()

    # ------------------------------------------------------------------
    # Probability map (grayscale, 0-255)
    # ------------------------------------------------------------------
    def save_probability_map(self, analysis_id: str, prob_map: np.ndarray) -> str:
        filename = f"{analysis_id}_prob.png"
        filepath = self.pred_dir / filename
        arr = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
        Image.fromarray((arr * 255).astype(np.uint8)).save(filepath, format="PNG")
        return filename

    def get_file_path(self, filename: str) -> Optional[Path]:
        p = self.pred_dir / filename
        return p if p.exists() else None

    def get_file_bytes(self, filename: str) -> Optional[bytes]:
        path = self.get_file_path(filename)
        if not path:
            return None
        with open(path, "rb") as f:
            return f.read()

    # ------------------------------------------------------------------
    # Overlay (original SAR + red mask)
    # ------------------------------------------------------------------
    def save_overlay(self, analysis_id: str, image: np.ndarray, mask: np.ndarray) -> str:
        filename = f"{analysis_id}_overlay.png"
        filepath = self.pred_dir / filename

        base = np.asarray(image, dtype=np.float32)
        if base.ndim == 3:
            base = base[..., 0]
        if base.max() > 1.0:
            base = base / 255.0
        base = np.clip(base, 0.0, 1.0)

        rgb = np.stack([base * 255.0] * 3, axis=-1)

        m = np.asarray(mask).astype(bool)
        if m.shape != base.shape:
            m = m[: base.shape[0], : base.shape[1]]

        # Blend a red tint where the mask is set.
        red = np.array([255.0, 60.0, 30.0], dtype=np.float32)
        rgb[m] = 0.5 * rgb[m] + 0.5 * red

        Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(filepath, format="PNG")
        return filename

    # ------------------------------------------------------------------
    # Candidate-region metadata (JSON)
    # ------------------------------------------------------------------
    def save_regions(self, analysis_id: str, regions: List[Dict[str, Any]]) -> str:
        filename = f"{analysis_id}_regions.json"
        filepath = self.pred_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(regions, f)
        return filename

    def get_regions(self, filename: str) -> List[Dict[str, Any]]:
        path = self.get_file_path(filename)
        if not path:
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning("Failed to read regions file %s: %s", filename, exc)
            return []


prediction_storage = PredictionStorage()
