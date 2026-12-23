"""Settings: editable pipeline defaults + read-only infrastructure, secrets status, pricing.

Secrets are never returned: only whether each key is set. Infrastructure values come from
environment variables and need a restart to change; the response names each variable.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import AppConfig, Settings, get_settings
from app.db.session import get_session
from app.services.experiments.service import TRACKED_PACKAGES, package_versions
from app.services.rag import prompts
from app.services.settings_store import ConfigStore

router = APIRouter(prefix="/settings", tags=["settings"])

LOCAL_PROVIDERS = {"fastembed", "sentence_transformers", "cross_encoder"}
EXTRA_PACKAGES = ("fastapi", "sqlalchemy", "pymupdf", "matplotlib", "seaborn")

# (settings attribute, environment variable, description) - read-only in the UI.
INFRASTRUCTURE = [
    (
        "embedding_device",
        "RAGBENCH_EMBEDDING_DEVICE",
        "Device for local embedding models (cpu/cuda; cuda fails loudly if unavailable)",
    ),
    ("reranker_device", "RAGBENCH_RERANKER_DEVICE", "Device for the cross-encoder reranker"),
    (
        "local_embedding_batch_size",
        "RAGBENCH_LOCAL_EMBEDDING_BATCH_SIZE",
        "Texts per batch for local embedding models",
    ),
    (
        "gemini_embedding_batch_size",
        "RAGBENCH_GEMINI_EMBEDDING_BATCH_SIZE",
        "Texts per Gemini embedding request",
    ),
    (
        "index_batch_size",
        "RAGBENCH_INDEX_BATCH_SIZE",
        "Chunks per embed + store step while indexing",
    ),
    ("reranker_batch_size", "RAGBENCH_RERANKER_BATCH_SIZE", "Pairs per cross-encoder batch"),
    (
        "embedding_cache_enabled",
        "RAGBENCH_EMBEDDING_CACHE_ENABLED",
        "Reuse vectors of identical texts (SQLite cache)",
    ),
    (
        "enabled_embedding_providers",
        "RAGBENCH_ENABLED_EMBEDDING_PROVIDERS",
        "Embedding providers loaded at startup",
    ),
    ("enabled_llm_providers", "RAGBENCH_ENABLED_LLM_PROVIDERS", "LLM providers loaded at startup"),
    ("enabled_rerankers", "RAGBENCH_ENABLED_RERANKERS", "Rerankers loaded at startup"),
    ("request_timeout_s", "RAGBENCH_REQUEST_TIMEOUT_S", "Timeout per provider request (seconds)"),
    (
        "max_retries",
        "RAGBENCH_MAX_RETRIES",
        "Attempts for transient provider errors (429/5xx/timeouts)",
    ),
    ("max_upload_mb", "RAGBENCH_MAX_UPLOAD_MB", "Maximum upload size per file"),
    ("max_files_per_upload", "RAGBENCH_MAX_FILES_PER_UPLOAD", "Maximum files per upload"),
]
SECRETS = [
    ("gemini_api_key", "GEMINI_API_KEY", ["Gemini generation / judge", "Gemini embeddings"]),
    ("groq_api_key", "GROQ_API_KEY", ["Groq generation / judge"]),
]


class SectionUpdate(BaseModel):
    values: dict[str, Any]


def get_config_store(request: Request) -> ConfigStore:
    return request.app.state.config_store


def _pricing(cfg: AppConfig) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for kind, entries in (
        ("llm", cfg.models.llm),
        ("embedding", cfg.models.embedding),
        ("reranker", cfg.models.reranker),
    ):
        for e in entries:
            seen.add((e.provider, e.model))
            price = cfg.price_for(e.provider, e.model)
            has_price = price is not None and (
                price.input_per_million is not None or price.output_per_million is not None
            )
            status = (
                "local" if e.provider in LOCAL_PROVIDERS else "configured" if has_price else "n/a"
            )
            rows.append(
                {
                    "kind": kind,
                    "provider": e.provider,
                    "model": e.model,
                    "label": e.label,
                    "status": status,
                    "input_per_million": price.input_per_million if price else None,
                    "output_per_million": price.output_per_million if price else None,
                }
            )
    for p in cfg.pricing:  # prices for models no longer in the catalog are still shown
        if (p.provider, p.model) not in seen:
            rows.append({**p.model_dump(), "kind": None, "label": None, "status": "not_in_catalog"})
    return rows


def _payload(store: ConfigStore, settings: Settings) -> dict[str, Any]:
    cfg = store.effective()
    return {
        "sections": store.describe(),
        "catalog": cfg.models.model_dump(),
        "rate_limits": cfg.presets.get("rate_limits") or {},
        "prompt_versions": {
            "answer": prompts.PROMPT_VERSION,
            "rewrite": prompts.REWRITE_PROMPT_VERSION,
        },
        "infrastructure": [
            {"key": attr, "env": env, "value": getattr(settings, attr), "description": desc}
            for attr, env, desc in INFRASTRUCTURE
        ],
        "secrets": [
            {"env": env, "configured": getattr(settings, attr) is not None, "used_by": used}
            for attr, env, used in SECRETS
        ],
        "pricing": _pricing(cfg),
        "dependencies": package_versions((*TRACKED_PACKAGES, *EXTRA_PACKAGES)),
    }


@router.get("")
def read_settings(
    store: ConfigStore = Depends(get_config_store),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Effective defaults (YAML + overrides), file defaults, and read-only configuration."""
    return _payload(store, settings)


@router.put("/{section}")
def update_section(
    section: str,
    body: SectionUpdate,
    session: Session = Depends(get_session),
    store: ConfigStore = Depends(get_config_store),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Change defaults of one section (partial values allowed). Validated before saving;
    values equal to the file default are not stored. Existing experiments are unaffected."""
    store.update(session, section, body.values)
    return _payload(store, settings)


@router.delete("/{section}")
def reset_section(
    section: str,
    session: Session = Depends(get_session),
    store: ConfigStore = Depends(get_config_store),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Reset a section to the defaults in configs/*.yaml."""
    store.reset(session, section)
    return _payload(store, settings)
