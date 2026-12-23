from __future__ import annotations

import time
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import __version__
from app.core.config import Settings, get_settings
from app.db.session import get_session
from app.services.vectorstore.chroma_health import check_chroma

router = APIRouter(tags=["health"])


class ComponentHealth(BaseModel):
    status: Literal["ok", "error"]
    latency_ms: float | None = None
    detail: str | None = None


class ProviderStatus(BaseModel):
    configured: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    environment: str
    components: dict[str, ComponentHealth]
    providers: dict[str, ProviderStatus]


def _check_db(session: Session) -> ComponentHealth:
    t0 = time.perf_counter()
    try:
        session.execute(text("SELECT 1"))
        return ComponentHealth(status="ok", latency_ms=round((time.perf_counter() - t0) * 1000, 2))
    except Exception as exc:  # report, don't crash the health endpoint
        return ComponentHealth(status="error", detail=type(exc).__name__)


@router.get("/health", response_model=HealthResponse)
def health(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Backend and dependency health. Reports whether provider keys are set, never the keys."""
    components = {
        "database": _check_db(session),
        "vector_store": ComponentHealth(**check_chroma(settings.chroma_dir)),
    }
    providers = {
        "gemini": ProviderStatus(configured=settings.gemini_api_key is not None),
        "groq": ProviderStatus(configured=settings.groq_api_key is not None),
    }
    overall = "ok" if all(c.status == "ok" for c in components.values()) else "degraded"
    return HealthResponse(
        status=overall,
        version=__version__,
        environment=settings.env,
        components=components,
        providers=providers,
    )
