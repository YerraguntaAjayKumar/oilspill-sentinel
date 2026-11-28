from fastapi import APIRouter
from app.database.connection import db

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check():
    db_status = await db.health_check()
    return {
        "status": "healthy",
        "service": "SAR Sentinel API",
        "version": "1.0.0",
        "database": db_status["status"],
    }
