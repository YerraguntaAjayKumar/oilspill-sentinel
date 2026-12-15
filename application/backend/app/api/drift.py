from fastapi import APIRouter, HTTPException

from app.schemas.common import APIResponse
from app.schemas.drift import DriftRequest
from app.services.drift_service import estimate_drift

router = APIRouter(prefix="/api/v1/drift", tags=["Drift"])


@router.post("/estimate")
def estimate(request: DriftRequest):
    try:
        result = estimate_drift(request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return APIResponse(success=True, data=result, message="Drift estimated")
