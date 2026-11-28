from fastapi import APIRouter, Query
from app.schemas.common import APIResponse, PaginatedResponse
from app.services.dataset_service import dataset_service

router = APIRouter(prefix="/api/v1/datasets", tags=["Datasets"])


@router.get("/summary")
async def get_dataset_summary():
    summary = dataset_service.get_summary()
    return APIResponse(success=True, data=summary.model_dump(), message="Dataset summary retrieved")


@router.get("/distribution")
async def get_dataset_distribution():
    dist = dataset_service.get_distribution()
    return APIResponse(success=True, data=dist, message="Patch coverage distribution retrieved")


@router.get("/batches")
async def get_dataset_batches():
    batches = dataset_service.get_batches()
    return APIResponse(success=True, data=[b.model_dump() for b in batches], message="Dataset storage batches retrieved")


@router.get("/scenes")
async def get_dataset_scenes(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    category: str = Query(None),
):
    scenes, total = dataset_service.get_scenes_paginated(page=page, page_size=page_size, category=category)
    total_pages = (total + page_size - 1) // page_size if total > 0 else 1
    paginated = PaginatedResponse(
        items=[s.model_dump() for s in scenes],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )
    return APIResponse(success=True, data=paginated.model_dump(), message="Scene records retrieved")


@router.get("/patches")
async def get_dataset_patch_stats():
    # Return structured overview of patch manifests without reading the entire 41MB CSV into RAM
    summary = dataset_service.get_summary()
    patch_stats = {
        "manifest_name": "patch_manifest_512_stride256.csv",
        "total_records": summary.total_patches,
        "train_split": summary.train_patches,
        "val_split": summary.val_patches,
        "test_split": summary.test_patches,
        "patch_dimensions": "512x512",
        "stride": 256,
        "coverage_bins": ["empty", "trace", "very_low", "low", "moderate", "high", "very_high"],
    }
    return APIResponse(success=True, data=patch_stats, message="Patch manifest statistics retrieved")
