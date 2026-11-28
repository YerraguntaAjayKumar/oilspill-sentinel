from fastapi import APIRouter, HTTPException, Query
from app.schemas.common import APIResponse, PaginatedResponse
from app.services.analysis_service import analysis_service

router = APIRouter(prefix="/api/v1/history", tags=["History"])


@router.get("")
async def get_history(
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
    return APIResponse(success=True, data=paginated.model_dump(), message="History records retrieved")


@router.get("/{analysis_id}")
async def get_history_detail(analysis_id: str):
    rec = await analysis_service.get_analysis(analysis_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Analysis history record not found.")
    return APIResponse(success=True, data=rec.model_dump(), message="History detail retrieved")


@router.delete("/{analysis_id}")
async def delete_history_record(analysis_id: str):
    deleted = await analysis_service.delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis record not found to delete.")
    return APIResponse(success=True, data={"deleted": True, "analysis_id": analysis_id}, message="Record deleted successfully")
