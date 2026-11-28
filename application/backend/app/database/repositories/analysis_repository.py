import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from app.database.connection import db
from app.schemas.analysis import AnalysisRecord, AnalysisStatus

logger = logging.getLogger(__name__)

# In-memory storage fallback when MongoDB is unavailable
_IN_MEMORY_ANALYSES: Dict[str, Dict[str, Any]] = {}


class AnalysisRepository:
    """Repository for analysis records with MongoDB and in-memory fallback."""

    def __init__(self):
        self._collection_name = "analyses"

    def _get_collection(self):
        database = db.get_db()
        if database is not None:
            return database[self._collection_name]
        return None

    async def create(self, record: AnalysisRecord) -> AnalysisRecord:
        doc = record.model_dump()
        collection = self._get_collection()
        if collection is not None:
            try:
                await collection.insert_one(doc)
            except Exception as exc:
                logger.warning("MongoDB insert failed, using in-memory: %s", exc)
                _IN_MEMORY_ANALYSES[record.analysis_id] = doc
        else:
            _IN_MEMORY_ANALYSES[record.analysis_id] = doc
        return record

    async def get_by_id(self, analysis_id: str) -> Optional[AnalysisRecord]:
        collection = self._get_collection()
        if collection is not None:
            try:
                doc = await collection.find_one({"analysis_id": analysis_id}, {"_id": 0})
                if doc:
                    return AnalysisRecord(**doc)
            except Exception as exc:
                logger.warning("MongoDB query failed, checking in-memory: %s", exc)
        doc = _IN_MEMORY_ANALYSES.get(analysis_id)
        if doc:
            return AnalysisRecord(**doc)
        return None

    async def list_paginated(
        self,
        page: int = 1,
        page_size: int = 10,
        status: Optional[str] = None,
        model_id: Optional[str] = None,
        search: Optional[str] = None,
    ) -> tuple[List[AnalysisRecord], int]:
        collection = self._get_collection()
        if collection is not None:
            try:
                query: Dict[str, Any] = {}
                if status:
                    query["processing_status"] = status
                if model_id:
                    query["model_id"] = model_id
                if search:
                    query["original_filename"] = {"$regex": search, "$options": "i"}

                total = await collection.count_documents(query)
                skip = (page - 1) * page_size
                cursor = collection.find(query, {"_id": 0}).sort("upload_timestamp", -1).skip(skip).limit(page_size)
                docs = await cursor.to_list(length=page_size)
                return [AnalysisRecord(**d) for d in docs], total
            except Exception as exc:
                logger.warning("MongoDB list failed, using in-memory fallback: %s", exc)

        # In-memory filtering
        items = list(_IN_MEMORY_ANALYSES.values())
        if status:
            items = [d for d in items if d.get("processing_status") == status]
        if model_id:
            items = [d for d in items if d.get("model_id") == model_id]
        if search:
            items = [d for d in items if search.lower() in d.get("original_filename", "").lower()]

        items.sort(key=lambda d: d.get("upload_timestamp", ""), reverse=True)
        total = len(items)
        skip = (page - 1) * page_size
        paged = items[skip : skip + page_size]
        return [AnalysisRecord(**d) for d in paged], total

    async def update(self, analysis_id: str, updates: Dict[str, Any]) -> Optional[AnalysisRecord]:
        collection = self._get_collection()
        if collection is not None:
            try:
                await collection.update_one({"analysis_id": analysis_id}, {"$set": updates})
                return await self.get_by_id(analysis_id)
            except Exception as exc:
                logger.warning("MongoDB update failed, updating in-memory: %s", exc)

        if analysis_id in _IN_MEMORY_ANALYSES:
            _IN_MEMORY_ANALYSES[analysis_id].update(updates)
            return AnalysisRecord(**_IN_MEMORY_ANALYSES[analysis_id])
        return None

    async def delete(self, analysis_id: str) -> bool:
        collection = self._get_collection()
        if collection is not None:
            try:
                result = await collection.delete_one({"analysis_id": analysis_id})
                _IN_MEMORY_ANALYSES.pop(analysis_id, None)
                return result.deleted_count > 0
            except Exception as exc:
                logger.warning("MongoDB delete failed: %s", exc)
        return _IN_MEMORY_ANALYSES.pop(analysis_id, None) is not None

    async def get_stats(self) -> Dict[str, int]:
        collection = self._get_collection()
        if collection is not None:
            try:
                total = await collection.count_documents({})
                oil = await collection.count_documents({"classification_result": "oil"})
                lookalike = await collection.count_documents({"classification_result": "lookalike"})
                no_oil = await collection.count_documents({"classification_result": "no_oil"})
                return {
                    "total": total,
                    "oil": oil,
                    "lookalike": lookalike,
                    "no_oil": no_oil,
                }
            except Exception as exc:
                logger.warning("MongoDB stats failed, using in-memory: %s", exc)

        items = list(_IN_MEMORY_ANALYSES.values())
        return {
            "total": len(items),
            "oil": sum(1 for d in items if d.get("classification_result") == "oil"),
            "lookalike": sum(1 for d in items if d.get("classification_result") == "lookalike"),
            "no_oil": sum(1 for d in items if d.get("classification_result") == "no_oil"),
        }


analysis_repo = AnalysisRepository()
