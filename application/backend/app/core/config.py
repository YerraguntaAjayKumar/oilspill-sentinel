from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    MONGO_URI: str = "mongodb://localhost:27017"
    DB_NAME: str = "sar_sentinel"
    UPLOAD_DIR: str = "./storage/uploads"
    PREDICTION_DIR: str = "./storage/predictions"
    PROJECT_ROOT: str = "../../"
    ENABLE_INFERENCE: bool = False
    MAX_UPLOAD_SIZE_MB: int = 500
    CORS_ORIGINS: List[str] = ["http://localhost:5173"]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v):
        if isinstance(v, str):
            return [origin.strip() for origin in v.split(",")]
        return v

    @property
    def models_dir(self) -> Path:
        return Path(self.PROJECT_ROOT) / "models"

    @property
    def manifests_dir(self) -> Path:
        return Path(self.PROJECT_ROOT) / "data" / "manifests"

    @property
    def upload_dir_path(self) -> Path:
        p = Path(self.UPLOAD_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def prediction_dir_path(self) -> Path:
        p = Path(self.PREDICTION_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
