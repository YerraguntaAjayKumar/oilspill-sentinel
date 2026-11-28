import asyncio
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
    MOTOR_AVAILABLE = True
except ImportError:
    AsyncIOMotorClient = None
    AsyncIOMotorDatabase = None
    MOTOR_AVAILABLE = False


class Database:
    """Singleton async MongoDB client with immediate in-memory fallback."""

    _instance: Optional["Database"] = None

    def __new__(cls) -> "Database":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._client = None
            cls._instance._db = None
        return cls._instance

    async def connect(self, uri: str = "mongodb://localhost:27017", db_name: str = "sar_sentinel") -> None:
        if not MOTOR_AVAILABLE:
            logger.info("Motor driver not installed; running in in-memory mode.")
            self._client = None
            self._db = None
            return

        try:
            client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=500, connectTimeoutMS=500)
            # Test connectivity with strict 500ms timeout
            await asyncio.wait_for(client.admin.command("ping"), timeout=0.5)
            self._client = client
            self._db = self._client[db_name]
            logger.info("Connected to MongoDB: %s / %s", uri, db_name)
        except Exception as exc:
            logger.info("MongoDB not running locally (%s); operating in in-memory repository mode.", exc)
            self._client = None
            self._db = None

    async def disconnect(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None
            logger.info("Disconnected from MongoDB")

    def get_db(self) -> Optional[Any]:
        return self._db

    async def health_check(self) -> dict:
        if not MOTOR_AVAILABLE or self._client is None:
            return {"status": "in_memory_fallback", "ping": None}
        try:
            result = await asyncio.wait_for(self._client.admin.command("ping"), timeout=0.5)
            return {"status": "connected", "ping": result}
        except Exception as exc:
            return {"status": "error", "ping": str(exc)}


db = Database()
