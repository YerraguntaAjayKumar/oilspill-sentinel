from fastapi import APIRouter, HTTPException
from app.core.config import Settings
from app.ml.preprocessing.profiles import (
    PROFILE_DEEP_SAR_PNG_V1,
    PROFILE_GEOMETRIC_FEATURES_V1,
    PROFILE_TIFF_2CH_ZSCORE_V1,
)
from app.schemas.common import APIResponse
from app.schemas.model import ModelRegistration
from app.services.model_registry_service import model_registry_service

router = APIRouter(prefix="/api/v1/models", tags=["Models"])
settings = Settings()


@router.get("")
async def list_models(model_type: str = None):
    models = await model_registry_service.list_models(model_type=model_type)
    return APIResponse(success=True, data=[m.model_dump() for m in models], message="Models retrieved")


@router.get("/status")
async def get_model_status():
    """Report model loading state without exposing filesystem paths."""
    models = await model_registry_service.list_models()
    inference_enabled = settings.ENABLE_INFERENCE
    models_dir = settings.models_dir

    entries = []
    for m in models:
        checkpoint_available = bool(
            m.checkpoint_filename and (models_dir / m.checkpoint_filename).exists()
        )
        live_ready = inference_enabled and checkpoint_available
        entries.append(
            {
                "model_id": m.model_id,
                "name": m.name,
                "model_type": m.model_type,
                "version": m.version,
                "is_active": m.is_active,
                "checkpoint_available": checkpoint_available,
                "inference_enabled": inference_enabled,
                "execution_mode": "live" if live_ready else "demonstration",
                "loaded": live_ready,
            }
        )

    active_seg = await model_registry_service.get_active_model("segmentation")
    active_cls = await model_registry_service.get_active_model("classification")

    data = {
        "inference_enabled": inference_enabled,
        "mode": "live" if inference_enabled else "demonstration",
        "models_dir_configured": True,
        "active_segmentation_model": active_seg.model_id if active_seg else None,
        "active_classification_model": active_cls.model_id if active_cls else None,
        "models": entries,
    }
    return APIResponse(success=True, data=data, message="Model status retrieved")


@router.get("/preprocessing-profiles")
async def list_preprocessing_profiles():
    profiles = [
        PROFILE_DEEP_SAR_PNG_V1,
        PROFILE_GEOMETRIC_FEATURES_V1,
        PROFILE_TIFF_2CH_ZSCORE_V1,
    ]
    return APIResponse(success=True, data=profiles, message="Preprocessing profiles retrieved")


@router.get("/{model_id}")
async def get_model(model_id: str):
    m = await model_registry_service.get_model(model_id)
    if not m:
        raise HTTPException(status_code=404, detail="Model not found in registry.")
    return APIResponse(success=True, data=m.model_dump(), message="Model retrieved")


@router.post("/register")
async def register_model(reg: ModelRegistration):
    try:
        new_model = await model_registry_service.register_model(reg)
        return APIResponse(success=True, data=new_model.model_dump(), message="Model registered successfully")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to register model: {exc}")


@router.post("/{model_id}/activate")
async def activate_model(model_id: str):
    activated = await model_registry_service.activate_model(model_id)
    if not activated:
        raise HTTPException(status_code=404, detail="Model not found to activate.")
    return APIResponse(success=True, data=activated.model_dump(), message=f"Model {activated.name} is now active")
