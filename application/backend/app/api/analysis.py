from typing import Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from app.schemas.common import APIResponse, PaginatedResponse
from app.services.analysis_service import analysis_service
from app.storage.image_storage import image_storage
from app.storage.prediction_storage import prediction_storage

router = APIRouter(prefix="/api/v1/analysis", tags=["Analysis"])
_running_analyses: set[str] = set()


@router.post("/upload")
async def upload_sar_image(
    file: UploadFile = File(...),
    threshold: float = Query(0.60, ge=0.0, le=1.0),
    model_id: Optional[str] = Query(None, description="Segmentation model_id to run; defaults to the active model"),
    preprocessing_profile_id: Optional[str] = Query(None, description="Preprocessing profile; defaults to the model's profile"),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
    try:
        res = await analysis_service.handle_upload(
            filename=file.filename or "uploaded.tif",
            content=content,
            threshold=threshold,
            model_id=model_id,
            preprocessing_profile_id=preprocessing_profile_id,
        )
        return APIResponse(success=True, data=res.model_dump(), message="Image uploaded successfully")
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload processing failed: {exc}")


@router.post("/{analysis_id}/predict")
async def run_analysis_prediction(
    analysis_id: str,
    threshold: float = Query(0.60, ge=0.0, le=1.0),
    model_id: Optional[str] = Query(None, description="Segmentation model_id to run; defaults to the model chosen at upload"),
    preprocessing_profile_id: Optional[str] = Query(None, description="Preprocessing profile; defaults to the model's profile"),
):
    if analysis_id in _running_analyses:
        raise HTTPException(status_code=409, detail="This image is already being analyzed.")
    _running_analyses.add(analysis_id)
    try:
        pred_res = await analysis_service.run_prediction(
            analysis_id=analysis_id,
            threshold=threshold,
            model_id=model_id,
            preprocessing_profile_id=preprocessing_profile_id,
        )
        return APIResponse(success=True, data=pred_res.model_dump(), message="Prediction completed successfully")
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {exc}")
    finally:
        _running_analyses.discard(analysis_id)


@router.get("")
async def list_analyses(
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    status: str = Query(None),
    model_id: str = Query(None),
    search: str = Query(None),
):
    items, total = await analysis_service.list_analyses(page=page, page_size=page_size, status=status, model_id=model_id, search=search)
    total_pages = (total + page_size - 1) // page_size if total > 0 else 1
    paginated = PaginatedResponse(
        items=[item.model_dump() for item in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )
    return APIResponse(success=True, data=paginated.model_dump(), message="Analyses retrieved")


@router.get("/{analysis_id}")
async def get_analysis_record(analysis_id: str):
    rec = await analysis_service.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return APIResponse(success=True, data=rec.model_dump(), message="Record retrieved")


@router.get("/{analysis_id}/status")
async def get_analysis_status(analysis_id: str):
    status = await analysis_service.get_status(analysis_id)
    if not status:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return APIResponse(success=True, data=status.model_dump(), message="Status retrieved")


@router.get("/{analysis_id}/regions")
async def get_analysis_regions(analysis_id: str):
    regions = await analysis_service.get_regions(analysis_id)
    if regions is None:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return APIResponse(success=True, data=regions, message="Candidate regions retrieved")


@router.get("/{analysis_id}/metrics")
async def get_analysis_metrics(analysis_id: str):
    metrics = await analysis_service.get_metrics(analysis_id)
    if not metrics:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return APIResponse(success=True, data=metrics, message="Analysis metrics retrieved")


@router.get("/{analysis_id}/overlay")
async def get_analysis_overlay(analysis_id: str):
    rec = await analysis_service.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    overlay_bytes = prediction_storage.get_file_bytes(f"{analysis_id}_overlay.png")
    if not overlay_bytes:
        raise HTTPException(status_code=404, detail="Overlay has not been generated yet.")
    return Response(content=overlay_bytes, media_type="image/png")


@router.get("/{analysis_id}/probability-map")
async def get_analysis_probability_map(analysis_id: str):
    rec = await analysis_service.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    if not rec.probability_map_path:
        raise HTTPException(status_code=404, detail="Probability map has not been generated yet.")
    prob_bytes = prediction_storage.get_file_bytes(rec.probability_map_path)
    if not prob_bytes:
        raise HTTPException(status_code=404, detail="Probability map file not found on disk.")
    return Response(content=prob_bytes, media_type="image/png")


@router.get("/{analysis_id}/visualization")
async def get_analysis_visualization(
    analysis_id: str,
    view_type: str = Query("image", pattern="^(image|mask|probability|overlay)$"),
):
    rec = await analysis_service.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    if view_type == "image":
        img_path = image_storage.get_image_path(rec.original_filename)
        if not img_path or not img_path.exists():
            raise HTTPException(status_code=404, detail="Original image not found on disk.")
        preview_bytes = image_storage.generate_preview_bytes(img_path)
        if not preview_bytes:
            raise HTTPException(status_code=500, detail="Failed to render image preview.")
        return Response(content=preview_bytes, media_type="image/png")

    if view_type == "mask":
        if not rec.prediction_output_path:
            raise HTTPException(status_code=404, detail="Prediction mask has not been generated yet.")
        mask_bytes = prediction_storage.get_mask_bytes(rec.prediction_output_path)
        if not mask_bytes:
            raise HTTPException(status_code=404, detail="Prediction mask file not found on disk.")
        return Response(content=mask_bytes, media_type="image/png")

    if view_type == "probability":
        if not rec.probability_map_path:
            raise HTTPException(status_code=404, detail="Probability map has not been generated yet.")
        prob_bytes = prediction_storage.get_file_bytes(rec.probability_map_path)
        if not prob_bytes:
            raise HTTPException(status_code=404, detail="Probability map file not found on disk.")
        return Response(content=prob_bytes, media_type="image/png")

    # overlay
    overlay_bytes = prediction_storage.get_file_bytes(f"{analysis_id}_overlay.png")
    if not overlay_bytes:
        raise HTTPException(status_code=404, detail="Overlay has not been generated yet.")
    return Response(content=overlay_bytes, media_type="image/png")
