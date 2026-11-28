"""Supported-configuration endpoint.

Exposes only the settings the backend actually honours, so the frontend can
build configuration UIs without hardcoding values.
"""
from fastapi import APIRouter

from app.core.config import Settings
from app.ml.preprocessing.profiles import ALL_PROFILES
from app.schemas.common import APIResponse

router = APIRouter(prefix="/api/v1/config", tags=["Configuration"])
settings = Settings()


@router.get("")
async def get_supported_configuration():
    data = {
        "supported_file_formats": [".tif", ".tiff", ".png", ".jpg", ".jpeg"],
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "inference_enabled": settings.ENABLE_INFERENCE,
        "segmentation_threshold": {
            "min": 0.10,
            "max": 0.90,
            "step": 0.05,
            "default": 0.60,
            "reported_best": 0.60,
        },
        "overlay_opacity": {"min": 0.0, "max": 1.0, "step": 0.05, "default": 0.65},
        "visualization_views": ["image", "mask", "probability", "overlay"],
        "model_types": ["segmentation", "classification"],
        "preprocessing_profiles": [
            {"profile_id": p["profile_id"], "name": p["name"], "input_channels": p["input_channels"]}
            for p in ALL_PROFILES
        ],
    }
    return APIResponse(success=True, data=data, message="Supported configuration retrieved")
