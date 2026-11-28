from app.api.health import router as health_router
from app.api.dashboard import router as dashboard_router
from app.api.analysis import router as analysis_router
from app.api.datasets import router as datasets_router
from app.api.models import router as models_router
from app.api.experiments import router as experiments_router
from app.api.history import router as history_router
from app.api.config import router as config_router

__all__ = [
    "health_router",
    "dashboard_router",
    "analysis_router",
    "datasets_router",
    "models_router",
    "experiments_router",
    "history_router",
    "config_router",
]
