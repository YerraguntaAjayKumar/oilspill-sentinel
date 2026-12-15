from datetime import datetime, timedelta, timezone

import httpx

from fastapi import APIRouter, HTTPException, Query
from pydantic import AwareDatetime, BaseModel
from pymongo.errors import PyMongoError
from rasterio.errors import RasterioError
from starlette.concurrency import run_in_threadpool

from app.database.connection import db
from app.schemas.analysis import AnalysisStatus
from app.schemas.common import APIResponse
from app.services.analysis_service import analysis_service
from app.services.tracking_service import candidate_boundary
from app.services.tracking_forecast import fetch_forecast, position_at
from app.storage.image_storage import image_storage
from app.storage.prediction_storage import prediction_storage

router = APIRouter(prefix="/api/v1/tracking", tags=["Tracking"])


class StartTracking(BaseModel):
    observed_at: AwareDatetime | None = None


async def _candidate(analysis_id: str, region_id: int):
    record = await analysis_service.get_analysis(analysis_id)
    if record is None:
        raise HTTPException(404, "Analysis not found.")
    if record.processing_status != AnalysisStatus.COMPLETED:
        raise HTTPException(409, "Complete the SAR analysis before creating a track.")
    image = image_storage.get_image_path(record.original_filename)
    if image is None or image.suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(422, "Tracking requires a georeferenced GeoTIFF. Pixel-only images can still be analyzed.")
    if record.segmentation_mode != "live":
        raise HTTPException(422, "Run live segmentation again to establish the source of this candidate.")
    mask = prediction_storage.get_mask_path(record.prediction_output_path) if record.prediction_output_path else None
    regions = await analysis_service.get_regions(analysis_id) or []
    region = next((item for item in regions if item["region_id"] == region_id), None)
    if mask is None or region is None:
        raise HTTPException(404, "Saved candidate or segmentation mask not found.")
    try:
        geometry = await run_in_threadpool(
            candidate_boundary, image, mask, region, record.preprocessing_profile_id
        )
    except (ValueError, RasterioError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {
        **geometry,
        "analysis_id": analysis_id,
        "region_id": region_id,
        "source_filename": record.original_filename,
        "model_id": record.model_id,
        "preprocessing_profile_id": record.preprocessing_profile_id,
        "threshold": record.threshold,
        "area_pixels": region["area_pixels"],
        "scene_pixels": (record.image_width or 0) * (record.image_height or 0) or None,
        "detected_pixel_percentage": record.predicted_oil_pixel_pct,
        "region_count": record.region_count,
    }


def _collection():
    database = db.get_db()
    if database is None:
        raise HTTPException(503, "Persistent tracking requires a MongoDB connection.")
    return database["spill_tracks"]


@router.get("/candidate/{analysis_id}/{region_id}")
async def preview_candidate(analysis_id: str, region_id: int):
    return APIResponse(success=True, data=await _candidate(analysis_id, region_id))


@router.post("/candidate/{analysis_id}/{region_id}")
async def create_track(analysis_id: str, region_id: int, request: StartTracking):
    collection = _collection()
    now = datetime.now(timezone.utc)
    candidate = await _candidate(analysis_id, region_id)
    metadata_time = candidate.get("acquisition_at")
    observation = request.observed_at or (datetime.fromisoformat(metadata_time) if metadata_time else None)
    if observation is None:
        raise HTTPException(422, "Enter a verified satellite acquisition time. This image has no supported acquisition timestamp.")
    if observation > now:
        raise HTTPException(422, "Satellite acquisition must be in the past.")
    track_id = f"{analysis_id}-r{region_id}"
    document = {
        **candidate,
        "track_id": track_id,
        "observed_at": observation.astimezone(timezone.utc).isoformat(),
        "observation_time_source": "user supplied" if request.observed_at else candidate.get("acquisition_source"),
        "created_at": now.isoformat(),
    }
    try:
        await collection.update_one({"_id": track_id}, {"$setOnInsert": document}, upsert=True)
    except PyMongoError as exc:
        raise HTTPException(503, "Could not persist the track in MongoDB.") from exc
    return await get_track(track_id)


@router.get("/candidate/{analysis_id}/{region_id}/demo")
async def preview_trajectory_demo(analysis_id: str, region_id: int):
    candidate = await _candidate(analysis_id, region_id)
    now = datetime.now(timezone.utc)
    simulated_start = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    try:
        forecast = await fetch_forecast({
            "centroid": candidate["centroid"],
            "observed_at": simulated_start.isoformat(),
        }, now)
    except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise HTTPException(503, "Live ocean data is unavailable for this demonstration.") from exc
    return APIResponse(success=True, data=forecast)


@router.get("/{track_id}")
async def get_track(track_id: str):
    try:
        document = await _collection().find_one({"_id": track_id}, {"_id": 0})
    except PyMongoError as exc:
        raise HTTPException(503, "Could not read tracks from MongoDB.") from exc
    if document is None:
        raise HTTPException(404, "Track not found.")
    return APIResponse(success=True, data=document)


@router.get("/{track_id}/forecast")
async def run_forecast(track_id: str, target_at: AwareDatetime = Query(...)):
    case = (await get_track(track_id)).data
    now = datetime.now(timezone.utc)
    observed = datetime.fromisoformat(case["observed_at"])
    if target_at <= observed or target_at > observed + timedelta(hours=72):
        raise HTTPException(422, "Choose a time after the satellite observation and within 72 hours of it.")
    forecast = case.get("forecast")
    if not forecast or now - datetime.fromisoformat(forecast["fetched_at"]) > timedelta(hours=1):
        try:
            forecast = await fetch_forecast(case, now)
        except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise HTTPException(503, "Environmental data is unavailable for this forecast.") from exc
    points = forecast["points"]
    if len(points) < 2 or target_at > datetime.fromisoformat(points[-1]["at"]):
        raise HTTPException(422, forecast["alert"] or "The selected time is outside environmental coverage.")
    return APIResponse(success=True, data={
        **forecast, "selected_estimate": position_at(points, target_at),
        "estimated_now": position_at(points, now),
    })


@router.get("")
async def list_tracks():
    try:
        documents = await _collection().find(
            {}, {"_id": 0, "forecast": 0}
        ).sort("created_at", -1).to_list(100)
    except PyMongoError as exc:
        raise HTTPException(503, "Could not read tracks from MongoDB.") from exc
    return APIResponse(success=True, data=documents)
