"""Provider status, keeping three facts apart:

* ``key_configured`` - the environment has the key (nothing is called);
* ``connection``     - result of the last explicit "check connection" (model listing only);
* ``verified``       - per model: the last real request that completed successfully
  (from normal use, or from an explicit minimal ``/verify`` request).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_embedding_registry, get_llm_registry, get_reranker_registry
from app.core.config import AppConfig, Settings, get_app_config, get_settings
from app.core.errors import NotFoundError
from app.db.base import as_utc
from app.db.models.settings import ProviderActivity
from app.db.session import get_session
from app.services.providers.check import API_PROVIDERS, check_provider, model_listing
from app.services.providers.verify import LLM_MAX_TOKENS, catalog_entry, verify_model

router = APIRouter(prefix="/providers", tags=["providers"])

PROVIDERS: list[dict[str, Any]] = [
    {"provider": "groq", "type": "api", "kinds": ["llm"], "label": "Groq"},
    {"provider": "gemini", "type": "api", "kinds": ["llm", "embedding"], "label": "Google Gemini"},
    {"provider": "fastembed", "type": "local", "kinds": ["embedding"], "label": "FastEmbed"},
    {
        "provider": "sentence_transformers",
        "type": "local",
        "kinds": ["embedding"],
        "label": "Sentence Transformers",
    },
    {"provider": "cross_encoder", "type": "local", "kinds": ["reranker"], "label": "Cross-encoder"},
]


def _connection(row: ProviderActivity | None) -> dict[str, Any] | None:
    if row is None:
        return None
    success, error = as_utc(row.last_success_at), as_utc(row.last_error_at)
    ok_last = success is not None and (error is None or success >= error)
    return {
        "status": "reachable" if ok_last else (row.last_error_code or "error"),
        "checked_at": row.last_success_at if ok_last else row.last_error_at,
        "latency_ms": row.last_latency_ms if ok_last else None,
        "message": None if ok_last else row.last_error_message,
        "models_listed": (row.details or {}).get("models_listed", {}),
        "last_reachable_at": row.last_success_at,
    }


def _activity(row: ProviderActivity | None) -> tuple[dict | None, dict | None]:
    if row is None:
        return None, None
    verified = (
        {
            "last_success_at": row.last_success_at,
            "success_count": row.success_count,
            "last_latency_ms": row.last_latency_ms,
        }
        if row.last_success_at
        else None
    )
    error = (
        {
            "at": row.last_error_at,
            "code": row.last_error_code,
            "message": row.last_error_message,
            "failure_count": row.failure_count,
            "after_last_success": row.last_success_at is None
            or as_utc(row.last_error_at) > as_utc(row.last_success_at),
        }
        if row.last_error_at
        else None
    )
    return verified, error


@router.get("")
def provider_status(
    request: Request,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    cfg: AppConfig = Depends(get_app_config),
) -> dict[str, Any]:
    rows = {(r.kind, r.provider, r.model): r for r in session.scalars(select(ProviderActivity))}
    status = {
        "llm": {s["provider"]: s for s in get_llm_registry(request).status()},
        "embedding": {s["provider"]: s for s in get_embedding_registry(request).status()},
        "reranker": {s["provider"]: s for s in get_reranker_registry(request).status()},
    }
    enabled = {
        "llm": set(settings.enabled_llm_providers),
        "embedding": set(settings.enabled_embedding_providers),
        "reranker": set(settings.enabled_rerankers),
    }
    providers = []
    for p in PROVIDERS:
        name = p["provider"]
        env = API_PROVIDERS.get(name)
        providers.append(
            {
                **p,
                "key_env": env,
                "key_configured": (getattr(settings, f"{name}_api_key") is not None)
                if env
                else None,
                "enabled": {k: name in enabled[k] for k in p["kinds"]},
                "checkable": env is not None,
                "connection": _connection(rows.get(("connection", name, ""))),
            }
        )
    models = []
    for kind, entries in (
        ("llm", cfg.models.llm),
        ("embedding", cfg.models.embedding),
        ("reranker", cfg.models.reranker),
    ):
        for e in entries:
            st = status[kind].get(e.provider)
            verified, error = _activity(rows.get((kind, e.provider, e.model)))
            models.append(
                {
                    "kind": kind,
                    "provider": e.provider,
                    "model": e.model,
                    "label": e.label,
                    "configured": True,  # listed in configs/models.yaml
                    "available": bool(st and st["available"]),
                    "reason": (st or {}).get("reason")
                    or (None if st else "provider is not enabled on this server"),
                    "verified": verified,
                    "last_error": error,
                }
            )
    return {"providers": providers, "models": models, "defaults": cfg.models.defaults}


@router.post("/{provider}/check")
def check_connection(
    provider: str,
    request: Request,
    settings: Settings = Depends(get_settings),
    cfg: AppConfig = Depends(get_app_config),
) -> dict[str, Any]:
    """List the provider's models with the configured key (free; no generation, no tokens)."""
    if provider not in API_PROVIDERS:
        raise NotFoundError(
            f"'{provider}' is not an API provider with a connection check",
            code="provider_not_checkable",
            details={"checkable": sorted(API_PROVIDERS)},
        )
    listers = getattr(request.app.state, "provider_listers", None)  # injected in tests
    result = check_provider(provider, settings, listers)
    listed = model_listing(cfg, provider, result.available_models) if result.ok else {}
    if result.status != "not_configured":
        request.app.state.activity.record_connection(
            provider,
            ok=result.ok,
            latency_ms=result.latency_ms,
            code=None if result.ok else result.status,
            message=result.message,
            details={"models_listed": listed},
        )
    return {
        "provider": provider,
        "status": result.status,
        "ok": result.ok,
        "latency_ms": result.latency_ms,
        "message": result.message,
        "models_listed": listed,
    }


class VerifyRequest(BaseModel):
    kind: Literal["llm", "embedding"]
    model: str = Field(min_length=1, max_length=200)


@router.post("/{provider}/verify")
def verify(
    provider: str,
    body: VerifyRequest,
    request: Request,
    cfg: AppConfig = Depends(get_app_config),
) -> dict[str, Any]:
    """Send ONE minimal real request to a catalog model (costs a few tokens).

    LLM: a one-word reply, ``max_tokens`` = 16. Embedding: one short query, cache bypassed.
    Success marks the model verified; a failure is recorded and returned (``ok: false``)
    with its error code. The model is never substituted.
    """
    if provider not in API_PROVIDERS:
        raise NotFoundError(
            f"'{provider}' is not an API provider; local models are verified by use",
            code="provider_not_verifiable",
            details={"verifiable": sorted(API_PROVIDERS)},
        )
    catalog_entry(cfg, body.kind, provider, body.model)
    result = verify_model(
        body.kind,
        provider,
        body.model,
        llm_registry=get_llm_registry(request),
        embedding_registry=get_embedding_registry(request),
    )
    request.app.state.activity.flush()  # make the outcome visible right away
    return {**result.as_dict(), "max_tokens": LLM_MAX_TOKENS if body.kind == "llm" else None}
