import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.database.connection import db
from app.schemas.model import ModelEntry

logger = logging.getLogger(__name__)

_IN_MEMORY_MODELS: Dict[str, Dict[str, Any]] = {}


class ModelRepository:
    """Repository for registered models with MongoDB and in-memory fallback."""

    def __init__(self):
        self._collection_name = "models"

    def _get_collection(self):
        database = db.get_db()
        if database is not None:
            return database[self._collection_name]
        return None

    async def create(self, model: ModelEntry) -> ModelEntry:
        doc = model.model_dump()
        collection = self._get_collection()
        if collection is not None:
            try:
                await collection.update_one({"model_id": model.model_id}, {"$set": doc}, upsert=True)
            except Exception as exc:
                logger.warning("MongoDB model upsert failed: %s", exc)
        _IN_MEMORY_MODELS[model.model_id] = doc
        return model

    async def get_by_id(self, model_id: str) -> Optional[ModelEntry]:
        collection = self._get_collection()
        if collection is not None:
            try:
                doc = await collection.find_one({"model_id": model_id}, {"_id": 0})
                if doc:
                    return ModelEntry(**doc)
            except Exception as exc:
                logger.warning("MongoDB get model failed: %s", exc)
        doc = _IN_MEMORY_MODELS.get(model_id)
        if doc:
            return ModelEntry(**doc)
        return None

    async def list_all(self, model_type: Optional[str] = None) -> List[ModelEntry]:
        collection = self._get_collection()
        if collection is not None:
            try:
                query = {"model_type": model_type} if model_type else {}
                cursor = collection.find(query, {"_id": 0})
                docs = await cursor.to_list(length=100)
                if docs:
                    return [ModelEntry(**d) for d in docs]
            except Exception as exc:
                logger.warning("MongoDB list models failed: %s", exc)

        items = list(_IN_MEMORY_MODELS.values())
        if model_type:
            items = [d for d in items if d.get("model_type") == model_type]
        return [ModelEntry(**d) for d in items]

    async def get_active(self, model_type: str = "segmentation") -> Optional[ModelEntry]:
        collection = self._get_collection()
        if collection is not None:
            try:
                doc = await collection.find_one({"model_type": model_type, "is_active": True}, {"_id": 0})
                if doc:
                    return ModelEntry(**doc)
            except Exception as exc:
                logger.warning("MongoDB get active model failed: %s", exc)

        for d in _IN_MEMORY_MODELS.values():
            if d.get("model_type") == model_type and d.get("is_active"):
                return ModelEntry(**d)
        return None

    async def activate(self, model_id: str) -> Optional[ModelEntry]:
        target = await self.get_by_id(model_id)
        if not target:
            return None

        collection = self._get_collection()
        if collection is not None:
            try:
                # Deactivate all of same type
                await collection.update_many({"model_type": target.model_type}, {"$set": {"is_active": False}})
                # Activate target
                await collection.update_one({"model_id": model_id}, {"$set": {"is_active": True}})
            except Exception as exc:
                logger.warning("MongoDB activate model failed: %s", exc)

        for mid, d in _IN_MEMORY_MODELS.items():
            if d.get("model_type") == target.model_type:
                d["is_active"] = (mid == model_id)

        target.is_active = True
        return target

    async def seed_from_file(self, json_path: Path) -> int:
        if not json_path.exists():
            logger.warning("Seed models file not found: %s", json_path)
            return 0
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            count = 0
            for item in data:
                entry = ModelEntry(**item)
                await self.create(entry)
                count += 1
            logger.info("Seeded %d models into registry", count)
            return count
        except Exception as exc:
            logger.error("Failed seeding models: %s", exc)
            return 0


model_repo = ModelRepository()
