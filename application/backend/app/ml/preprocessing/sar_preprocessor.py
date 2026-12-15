"""
SAR image preprocessing utilities.

Handles TIFF and PNG validation, preview generation, and
inference preprocessing per profile.
"""
import io
import logging
from pathlib import Path
from typing import Optional

import numpy as np

from app.ml.preprocessing.profiles import PROFILES_BY_ID

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports — graceful fallback if not installed
# ---------------------------------------------------------------------------
try:
    import rasterio
    _RASTERIO_AVAILABLE = True
except ImportError:
    _RASTERIO_AVAILABLE = False
    logger.warning("rasterio not installed — TIFF support disabled")

try:
    from PIL import Image
    _PILLOW_AVAILABLE = True
except ImportError:
    _PILLOW_AVAILABLE = False
    logger.warning("Pillow not installed — PNG support disabled")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_tiff(path: str) -> dict:
    """
    Open a TIFF with rasterio and return metadata.

    Returns:
        dict with keys: valid (bool), width, height, bands, dtype, error (str).
    """
    if not _RASTERIO_AVAILABLE:
        return {"valid": False, "width": None, "height": None,
                "bands": None, "dtype": None, "error": "rasterio not installed"}
    try:
        with rasterio.open(path) as src:
            return {
                "valid": True,
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "dtype": str(src.dtypes[0]),
                "crs": str(src.crs) if src.crs else None,
                "error": "",
            }
    except Exception as exc:
        return {"valid": False, "width": None, "height": None,
                "bands": None, "dtype": None, "error": str(exc)}


def validate_png(path: str) -> dict:
    """
    Open a PNG with Pillow and return metadata.

    Returns:
        dict with keys: valid (bool), width, height, bands, dtype, error (str).
    """
    if not _PILLOW_AVAILABLE:
        return {"valid": False, "width": None, "height": None,
                "bands": None, "dtype": None, "error": "Pillow not installed"}
    try:
        img = Image.open(path)
        mode_to_bands = {"L": 1, "RGB": 3, "RGBA": 4, "1": 1, "P": 1,
                         "LA": 2, "F": 1, "I": 1}
        bands = mode_to_bands.get(img.mode, len(img.getbands()))
        return {
            "valid": True,
            "width": img.width,
            "height": img.height,
            "bands": bands,
            "dtype": "uint8",
            "error": "",
        }
    except Exception as exc:
        return {"valid": False, "width": None, "height": None,
                "bands": None, "dtype": None, "error": str(exc)}


# ---------------------------------------------------------------------------
# Preview generation
# ---------------------------------------------------------------------------

def read_tiff_preview(path: str, max_size: int = 512) -> bytes:
    """
    Read the first band of a TIFF, rescale to 8-bit, return PNG bytes.

    Args:
        path: Path to the TIFF file.
        max_size: Maximum dimension of the returned preview image.

    Returns:
        PNG-encoded bytes.
    """
    if not _RASTERIO_AVAILABLE or not _PILLOW_AVAILABLE:
        raise RuntimeError("rasterio and Pillow are required for preview generation")

    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float32)

    # Handle NaN / inf
    band = np.where(np.isfinite(band), band, 0.0)

    vmin, vmax = band.min(), band.max()
    if vmax > vmin:
        band = (band - vmin) / (vmax - vmin) * 255.0
    else:
        band = np.zeros_like(band)

    img = Image.fromarray(band.astype(np.uint8), mode="L")

    # Resize if needed
    if max(img.width, img.height) > max_size:
        ratio = max_size / max(img.width, img.height)
        new_w = max(1, int(img.width * ratio))
        new_h = max(1, int(img.height * ratio))
        img = img.resize((new_w, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def read_png_preview(path: str, max_size: int = 512) -> bytes:
    """Return (possibly resized) PNG bytes for a given PNG file."""
    if not _PILLOW_AVAILABLE:
        raise RuntimeError("Pillow is required for preview generation")

    img = Image.open(path).convert("L")
    if max(img.width, img.height) > max_size:
        ratio = max_size / max(img.width, img.height)
        img = img.resize(
            (max(1, int(img.width * ratio)), max(1, int(img.height * ratio))),
            Image.LANCZOS,
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Inference preprocessing
# ---------------------------------------------------------------------------

def preprocess_for_inference(path: str, profile_id: str) -> np.ndarray:
    """
    Load and preprocess an image for inference according to the given profile.

    Args:
        path: Path to the image file.
        profile_id: One of the profile IDs defined in profiles.py.

    Returns:
        Preprocessed numpy array ready for the model adapter.
    """
    profile = PROFILES_BY_ID.get(profile_id)
    if profile is None:
        raise ValueError(f"Unknown preprocessing profile: {profile_id}")

    fmt = profile["input_format"]
    method = profile["normalization_method"]

    # --- Load ---
    if fmt == "png":
        if not _PILLOW_AVAILABLE:
            raise RuntimeError("Pillow not installed")
        with Image.open(path) as source:
            if source.format == "TIFF" and source.mode != "L":
                raise ValueError("Deep-SAR requires a single-band, 8-bit TIFF. Prepare this TIFF before analysis.")
            arr = np.array(source.convert("L"), dtype=np.float32)  # (H, W)
    elif fmt == "tiff":
        if not _RASTERIO_AVAILABLE:
            raise RuntimeError("rasterio not installed")
        with rasterio.open(path) as src:
            n_bands = min(src.count, profile.get("input_channels") or src.count)
            bands = [src.read(i + 1).astype(np.float32) for i in range(n_bands)]
        arr = np.stack(bands, axis=0)  # (C, H, W)
    else:
        raise ValueError(f"Unsupported input format: {fmt}")

    # --- Normalise ---
    if method == "divide_255":
        arr = arr / 255.0
    elif method == "zscore":
        means = profile.get("mean", [])
        stds = profile.get("std", [])
        if arr.ndim == 3 and means and stds:
            for c in range(arr.shape[0]):
                m = means[c] if c < len(means) else 0.0
                s = stds[c] if c < len(stds) else 1.0
                arr[c] = (arr[c] - m) / (s if s != 0 else 1.0)
        elif arr.ndim == 2 and means:
            arr = (arr - means[0]) / (stds[0] if stds else 1.0)
    # "none" — leave as-is

    return arr
