import logging
from pathlib import Path
from typing import List, Optional

from app.core.config import Settings
from app.database.repositories.model_repository import model_repo
from app.schemas.model import ModelEntry, ModelRegistration

logger = logging.getLogger(__name__)


class ModelRegistryService:
    """Service for managing model registrations, versions, and activations."""

    def __init__(self, settings: Optional[Settings] = None):
        self._settings = settings or Settings()
        self._repo = model_repo

    async def list_models(self, model_type: Optional[str] = None) -> List[ModelEntry]:
        return await self._repo.list_all(model_type=model_type)

    async def get_model(self, model_id: str) -> Optional[ModelEntry]:
        return await self._repo.get_by_id(model_id)

    async def get_active_model(self, model_type: str = "segmentation") -> Optional[ModelEntry]:
        return await self._repo.get_active(model_type=model_type)

    async def activate_model(self, model_id: str) -> Optional[ModelEntry]:
        return await self._repo.activate(model_id)

    async def register_model(self, reg: ModelRegistration) -> ModelEntry:
        import uuid
        from datetime import datetime, timezone

        model_id = f"{reg.name.lower().replace(' ', '_')}_{reg.version.replace('.', '_')}_{uuid.uuid4().hex[:6]}"
        entry = ModelEntry(
            model_id=model_id,
            name=reg.name,
            model_type=reg.model_type,
            version=reg.version,
            architecture=reg.architecture,
            checkpoint_filename=reg.checkpoint_filename,
            preprocessing_profile_id=reg.preprocessing_profile_id,
            metrics=reg.metrics,
            registration_date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            is_active=False,
            notes=reg.notes,
        )
        return await self._repo.create(entry)

    async def seed_initial_models(self) -> int:
        json_path = Path(__file__).resolve().parent.parent / "model_registry" / "initial_models.json"
        existing = await self._repo.list_all()
        if not existing:
            return await self._repo.seed_from_file(json_path)
        return 0


model_registry_service = ModelRegistryService()
