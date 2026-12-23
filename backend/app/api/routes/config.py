from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.config import AppConfig, ModelCatalog, Settings, get_app_config, get_settings

router = APIRouter(prefix="/config", tags=["config"])


class UploadLimits(BaseModel):
    max_upload_mb: int
    max_files_per_upload: int
    allowed_extensions: list[str]


@router.get("/upload", response_model=UploadLimits)
def upload_limits(settings: Settings = Depends(get_settings)) -> UploadLimits:
    """Upload constraints, so the UI shows the real limits (the server still enforces them)."""
    return UploadLimits(
        max_upload_mb=settings.max_upload_mb,
        max_files_per_upload=settings.max_files_per_upload,
        allowed_extensions=settings.allowed_extensions,
    )


@router.get("/models", response_model=ModelCatalog)
def list_models(cfg: AppConfig = Depends(get_app_config)) -> ModelCatalog:
    """Model catalog from configs/models.yaml (drives UI dropdowns; nothing hardcoded)."""
    return cfg.models
