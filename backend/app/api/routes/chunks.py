from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_embedding_registry
from app.core.config import AppConfig, Settings, get_app_config, get_settings
from app.core.errors import NotFoundError
from app.db.models import Chunk, ChunkingConfig
from app.db.session import get_session
from app.schemas.chunks import (
    ChunkConfigOut,
    ChunkingPreviewResponse,
    ChunkingRequest,
    ChunkOut,
    SemanticDiagnosticsOut,
    StoreChunksResponse,
    StoredChunksResponse,
    StrategiesResponse,
    StrategyInfo,
)
from app.services.chunking.params import PARAM_MODELS, resolve_params
from app.services.chunking.service import chunk_id, run_chunking, store_chunks
from app.services.chunking.tokens import TOKENIZER_NAME
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.ingestion.service import get_document_or_404
from app.services.settings_store import DEFAULT_CHUNKING_KEY

router = APIRouter(prefix="/chunks", tags=["chunks"])

_DESCRIPTIONS = {
    "fixed": ("Fixed-size", "Recursive character splitting with a moderate chunk size."),
    "large": ("Large chunks", "Larger contextual chunks that preserve surrounding text."),
    "semantic": (
        "Semantic",
        "Boundaries where consecutive sentences diverge in meaning (embedding distance).",
    ),
}


@router.get("/strategies", response_model=StrategiesResponse)
def list_strategies(
    cfg: AppConfig = Depends(get_app_config),
    embeddings: EmbeddingRegistry = Depends(get_embedding_registry),
) -> StrategiesResponse:
    """Strategies with their defaults and JSON schemas (drives the Chunk Explorer forms)."""
    out = []
    for name, model in PARAM_MODELS.items():
        label, desc = _DESCRIPTIONS[name]
        try:
            defaults = resolve_params(
                name, None, cfg.presets, cfg.models.defaults.get("embedding")
            ).model_dump()
        except ValueError:
            defaults = None
        available, reason = True, None
        if name == "semantic":
            provider = (defaults or {}).get("embedding", {}).get("provider")
            if provider not in embeddings.providers:
                available = False
                reason = (
                    f"Semantic chunking uses the embedding provider '{provider}', which is not "
                    "available on this server (see Settings)."
                )
        out.append(
            StrategyInfo(
                name=name,
                label=label,
                description=desc,
                defaults=defaults,
                schema=model.model_json_schema(),
                available=available,
                unavailable_reason=reason,
            )
        )
    return StrategiesResponse(
        strategies=out,
        tokenizer=TOKENIZER_NAME,
        default_strategy=cfg.presets.get(DEFAULT_CHUNKING_KEY, "fixed"),
    )


def _run(document_id, req, session, cfg, embeddings):  # noqa: ANN001, ANN202
    doc = get_document_or_404(session, document_id)
    result = run_chunking(
        session,
        doc,
        req.strategy,
        req.params,
        presets=cfg.presets,
        default_embedding=cfg.models.defaults.get("embedding"),
        embeddings=embeddings,
    )
    return doc, result


@router.post("/{document_id}/preview", response_model=ChunkingPreviewResponse)
def preview_chunks(
    document_id: str,
    req: ChunkingRequest,
    session: Session = Depends(get_session),
    cfg: AppConfig = Depends(get_app_config),
    settings: Settings = Depends(get_settings),
    embeddings: EmbeddingRegistry = Depends(get_embedding_registry),
) -> ChunkingPreviewResponse:
    """Chunk a document with the given strategy/params without storing anything."""
    doc, result = _run(document_id, req, session, cfg, embeddings)
    limit = settings.preview_max_chunks
    d = result.diagnostics
    return ChunkingPreviewResponse(
        document_id=doc.id,
        strategy=result.strategy,
        config_id=result.config_id,
        params=result.params,
        stats=result.stats,
        elapsed_ms=result.elapsed_ms,
        truncated=len(result.chunks) > limit,
        chunks=[
            ChunkOut(
                index=c.index,
                id=chunk_id(doc.id, result.config_id, c.index),
                text=c.text,
                char_start=c.char_start,
                char_end=c.char_end,
                pages=c.pages,
                page_start=c.page_start,
                page_end=c.page_end,
                char_count=len(c.text),
                token_count=c.token_count,
            )
            for c in result.chunks[:limit]
        ],
        diagnostics=SemanticDiagnosticsOut(**d.__dict__) if d else None,
    )


@router.post("/{document_id}", response_model=StoreChunksResponse)
def create_chunks(
    document_id: str,
    req: ChunkingRequest,
    force: bool = Query(False, description="Recompute even if this config is already stored"),
    session: Session = Depends(get_session),
    cfg: AppConfig = Depends(get_app_config),
    embeddings: EmbeddingRegistry = Depends(get_embedding_registry),
) -> StoreChunksResponse:
    """Chunk and persist. An identical (document, config) chunk set is reused, not recomputed."""
    doc, result = _run(document_id, req, session, cfg, embeddings)
    count, created = store_chunks(session, doc, result, force=force)
    return StoreChunksResponse(
        document_id=doc.id,
        config_id=result.config_id,
        strategy=result.strategy,
        chunk_count=count,
        created=created,
    )


@router.get("/{document_id}", response_model=StoredChunksResponse)
def get_chunks(
    document_id: str,
    chunking_config_id: str | None = Query(None),
    offset: int = Query(0, ge=0),
    limit: int = Query(200, ge=1, le=2000),
    session: Session = Depends(get_session),
) -> StoredChunksResponse:
    """Stored chunks for inspection. Without a config ID, lists the stored chunk sets only."""
    doc = get_document_or_404(session, document_id)
    rows = session.execute(
        select(ChunkingConfig, func.count(Chunk.id))
        .join(Chunk, Chunk.chunking_config_id == ChunkingConfig.id)
        .where(Chunk.document_id == doc.id)
        .group_by(ChunkingConfig.id)
    ).all()
    configs = [
        ChunkConfigOut(config_id=c.id, strategy=c.strategy, params=c.params, chunk_count=n)
        for c, n in rows
    ]
    chunks: list[ChunkOut] = []
    total = 0
    if chunking_config_id:
        match = next((c for c in configs if c.config_id == chunking_config_id), None)
        if match is None:
            raise NotFoundError(
                "No stored chunks for this document and chunking config",
                details={"chunking_config_id": chunking_config_id},
            )
        total = match.chunk_count
        stored = session.scalars(
            select(Chunk)
            .where(Chunk.document_id == doc.id, Chunk.chunking_config_id == chunking_config_id)
            .order_by(Chunk.chunk_index)
            .offset(offset)
            .limit(limit)
        )
        chunks = [
            ChunkOut(
                index=c.chunk_index,
                id=c.id,
                text=c.text,
                char_start=c.metadata_.get("char_start"),
                char_end=c.metadata_.get("char_end"),
                pages=c.pages,
                page_start=c.page_start,
                page_end=c.page_end,
                char_count=c.char_count,
                token_count=c.token_count,
            )
            for c in stored
        ]
    return StoredChunksResponse(
        document_id=doc.id,
        configs=configs,
        config_id=chunking_config_id,
        total=total,
        chunks=chunks,
    )
