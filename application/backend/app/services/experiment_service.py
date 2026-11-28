import logging
from pathlib import Path
from typing import List, Optional

from app.database.repositories.experiment_repository import experiment_repo
from app.schemas.experiment import ExperimentRecord

logger = logging.getLogger(__name__)


class ExperimentService:
    """Service for managing model evaluation results and experiment benchmarks."""

    def __init__(self):
        self._repo = experiment_repo

    async def list_experiments(self, model_type: Optional[str] = None) -> List[ExperimentRecord]:
        return await self._repo.list_all(model_type=model_type)

    async def get_experiment(self, exp_id: str) -> Optional[ExperimentRecord]:
        return await self._repo.get_by_id(exp_id)

    async def create_experiment(self, exp: ExperimentRecord) -> ExperimentRecord:
        return await self._repo.create(exp)

    async def seed_initial_experiments(self) -> int:
        json_path = Path(__file__).resolve().parent.parent / "model_registry" / "initial_experiments.json"
        existing = await self._repo.list_all()
        if not existing:
            return await self._repo.seed_from_file(json_path)
        return 0


experiment_service = ExperimentService()
