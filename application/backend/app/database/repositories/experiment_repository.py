import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.database.connection import db
from app.schemas.experiment import ExperimentRecord

logger = logging.getLogger(__name__)

_IN_MEMORY_EXPERIMENTS: Dict[str, Dict[str, Any]] = {}


class ExperimentRepository:
    """Repository for experiment records with MongoDB and in-memory fallback."""

    def __init__(self):
        self._collection_name = "experiments"

    def _get_collection(self):
        database = db.get_db()
        if database is not None:
            return database[self._collection_name]
        return None

    async def create(self, exp: ExperimentRecord) -> ExperimentRecord:
        doc = exp.model_dump()
        collection = self._get_collection()
        if collection is not None:
            try:
                await collection.update_one({"experiment_id": exp.experiment_id}, {"$set": doc}, upsert=True)
            except Exception as exc:
                logger.warning("MongoDB experiment upsert failed: %s", exc)
        _IN_MEMORY_EXPERIMENTS[exp.experiment_id] = doc
        return exp

    async def get_by_id(self, exp_id: str) -> Optional[ExperimentRecord]:
        collection = self._get_collection()
        if collection is not None:
            try:
                doc = await collection.find_one({"experiment_id": exp_id}, {"_id": 0})
                if doc:
                    return ExperimentRecord(**doc)
            except Exception as exc:
                logger.warning("MongoDB get experiment failed: %s", exc)
        doc = _IN_MEMORY_EXPERIMENTS.get(exp_id)
        if doc:
            return ExperimentRecord(**doc)
        return None

    async def list_all(self, model_type: Optional[str] = None) -> List[ExperimentRecord]:
        collection = self._get_collection()
        if collection is not None:
            try:
                query = {"model_type": model_type} if model_type else {}
                cursor = collection.find(query, {"_id": 0})
                docs = await cursor.to_list(length=100)
                if docs:
                    return [ExperimentRecord(**d) for d in docs]
            except Exception as exc:
                logger.warning("MongoDB list experiments failed: %s", exc)

        items = list(_IN_MEMORY_EXPERIMENTS.values())
        if model_type:
            items = [d for d in items if d.get("model_type") == model_type]
        return [ExperimentRecord(**d) for d in items]

    async def seed_from_file(self, json_path: Path) -> int:
        if not json_path.exists():
            logger.warning("Seed experiments file not found: %s", json_path)
            return 0
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            count = 0
            for item in data:
                entry = ExperimentRecord(**item)
                await self.create(entry)
                count += 1
            logger.info("Seeded %d experiments", count)
            return count
        except Exception as exc:
            logger.error("Failed seeding experiments: %s", exc)
            return 0


experiment_repo = ExperimentRepository()
