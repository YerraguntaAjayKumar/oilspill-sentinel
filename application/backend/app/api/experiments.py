from fastapi import APIRouter, HTTPException
from app.schemas.common import APIResponse
from app.schemas.experiment import ExperimentRecord
from app.services.experiment_service import experiment_service

router = APIRouter(prefix="/api/v1/experiments", tags=["Experiments"])


@router.get("")
async def list_experiments(model_type: str = None):
    exps = await experiment_service.list_experiments(model_type=model_type)
    return APIResponse(success=True, data=[e.model_dump() for e in exps], message="Experiments retrieved")


@router.get("/{experiment_id}")
async def get_experiment(experiment_id: str):
    exp = await experiment_service.get_experiment(experiment_id)
    if not exp:
        raise HTTPException(status_code=404, detail="Experiment record not found.")
    return APIResponse(success=True, data=exp.model_dump(), message="Experiment retrieved")


@router.post("/import")
async def import_experiment(record: ExperimentRecord):
    created = await experiment_service.create_experiment(record)
    return APIResponse(success=True, data=created.model_dump(), message="Experiment imported successfully")
