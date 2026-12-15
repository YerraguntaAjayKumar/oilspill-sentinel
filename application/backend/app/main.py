from contextlib import asynccontextmanager
import asyncio
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    analysis_router,
    config_router,
    dashboard_router,
    datasets_router,
    experiments_router,
    health_router,
    history_router,
    models_router,
)
from app.core.config import Settings
from app.api.drift import router as drift_router
from app.api.tracking import router as tracking_router
from app.core.logging import setup_logging
from app.database.connection import db
from app.services.experiment_service import experiment_service
from app.services.model_registry_service import model_registry_service
from app.services.tracking_forecast import refresh_tracking

setup_logging()
logger = logging.getLogger(__name__)
settings = Settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup sequence
    logger.info("Starting SAR Sentinel API...")
    await db.connect(uri=settings.MONGO_URI, db_name=settings.DB_NAME)

    # Seed initial models and experiment benchmarks if not already present
    seeded_models = await model_registry_service.seed_initial_models()
    seeded_exps = await experiment_service.seed_initial_experiments()
    logger.info("Startup complete. Seeded %d models and %d experiments.", seeded_models, seeded_exps)

    tracking_worker = asyncio.create_task(refresh_tracking())
    try:
        yield
    finally:
        tracking_worker.cancel()
        await asyncio.gather(tracking_worker, return_exceptions=True)
        logger.info("Shutting down SAR Sentinel API...")
        await db.disconnect()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="SAR Sentinel API",
    description="Independent Full-Stack Oil Spill Detection, Analysis, and Monitoring Platform",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(health_router)
app.include_router(dashboard_router)
app.include_router(analysis_router)
app.include_router(drift_router)
app.include_router(tracking_router)
app.include_router(datasets_router)
app.include_router(models_router)
app.include_router(experiments_router)
app.include_router(history_router)
app.include_router(config_router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "title": "SAR Sentinel API",
        "description": "Satellite-Based Oil Spill Detection and Monitoring System",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
