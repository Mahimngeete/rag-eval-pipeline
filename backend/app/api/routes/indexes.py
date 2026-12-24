from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_embedding_registry, get_job_runner, get_vector_store
from app.core.config import AppConfig, Settings, get_app_config, get_settings
from app.core.errors import NotFoundError
from app.db.models import (
    ChunkingConfig,
    Document,
    EmbeddingConfig,
    IndexDocument,
    IndexStatus,
    VectorIndex,
)
from app.db.session import get_session, get_sessionmaker
from app.schemas.indexes import (
    EmbeddingProvidersResponse,
    IndexConfigOut,
    IndexDetailOut,
    IndexDocumentOut,
    IndexRequest,
    IndexRequestResponse,
    IndexSummaryOut,
)
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.indexing import service as indexing
from app.services.ingestion.service import get_document_or_404
from app.services.jobs.runner import JobRunner
from app.services.vectorstore.chroma import VectorStore

router = APIRouter(tags=["indexes"])


def _config_out(s: Session, index: VectorIndex) -> IndexConfigOut:
    cc = s.get(ChunkingConfig, index.chunking_config_id)
    ec = s.get(EmbeddingConfig, index.embedding_config_id)
    assert cc is not None and ec is not None
    return IndexConfigOut(
        index_id=index.id,
        collection_name=index.collection_name,
        distance_metric=index.distance_metric,
        chunking_config_id=cc.id,
        chunking_strategy=cc.strategy,
        chunking_params=cc.params,
        embedding_config_id=ec.id,
        embedding_provider=ec.provider,
        embedding_model=ec.model,
        embedding_dimension=ec.dimension,
        embedding_params=ec.params,
        created_at=index.created_at,
    )


def _entry_out(e: IndexDocument, filename: str | None = None) -> IndexDocumentOut:
    return IndexDocumentOut(
        index_id=e.index_id,
        document_id=e.document_id,
        filename=filename,
        status=e.status,
        chunk_count=e.chunk_count,
        embed_ms=e.embed_ms,
        stats=e.stats or {},
        error=e.error,
        job_id=e.job_id,
        updated_at=e.updated_at,
    )


def _summary(s: Session, store: VectorStore, index: VectorIndex, detail: bool = False):  # noqa: ANN202
    rows = s.execute(
        select(IndexDocument, Document.filename)
        .join(Document, Document.id == IndexDocument.document_id)
        .where(IndexDocument.index_id == index.id)
        .order_by(IndexDocument.updated_at.desc())
    ).all()
    done = [e for e, _ in rows if e.status == IndexStatus.INDEXED]
    chunks = sum(e.chunk_count for e in done)
    embed = sum(e.embed_ms or 0 for e in done)
    measured = sum((e.stats or {}).get("measured_chunks", 0) for e in done)
    measured_ms = sum((e.stats or {}).get("measured_embed_ms", 0) for e in done)
    base = _config_out(s, index).model_dump()
    summary = dict(
        **base,
        documents_indexed=len(done),
        documents_failed=sum(1 for e, _ in rows if e.status == IndexStatus.FAILED),
        documents_in_progress=sum(1 for e, _ in rows if e.status in IndexStatus.ACTIVE),
        chunks_indexed=chunks,
        vectors_in_store=store.count(index.collection_name),
        total_embed_ms=round(embed, 1),
        embed_ms_per_chunk=round(measured_ms / measured, 3) if measured else None,
        measured_chunks=measured,
        cache_hits=sum((e.stats or {}).get("cache_hits", 0) for e in done),
        cache_misses=sum((e.stats or {}).get("cache_misses", 0) for e in done),
    )
    if detail:
        return IndexDetailOut(**summary, documents=[_entry_out(e, f) for e, f in rows])
    return IndexSummaryOut(**summary)


@router.post("/documents/{document_id}/index", response_model=IndexRequestResponse)
def index_document(
    document_id: str,
    req: IndexRequest,
    response: Response,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    cfg: AppConfig = Depends(get_app_config),
    registry: EmbeddingRegistry = Depends(get_embedding_registry),
    store: VectorStore = Depends(get_vector_store),
    runner: JobRunner = Depends(get_job_runner),
) -> IndexRequestResponse:
    """Index a document with the chosen chunking + embedding configuration.

    Returns 200 with ``reused=true`` when an identical configuration is already fully
    indexed (nothing is recomputed); otherwise 202 with a job to poll.
    """
    doc = get_document_or_404(session, document_id)
    plan, _provider = indexing.plan_index(
        chunking=req.chunking.model_dump(),
        embedding=req.embedding.model_dump(),
        distance=req.distance_metric,
        presets=cfg.presets,
        default_embedding=cfg.models.defaults.get("embedding"),
        registry=registry,
    )
    outcome = indexing.request_indexing(session, store, doc, plan, force=req.force)
    job_id = None
    if not outcome.reused:
        sf = get_sessionmaker()
        job_id = runner.submit(
            "index_document",
            {"document_id": document_id, "index_id": plan.index_id},
            lambda ctx: indexing.run_index_job(
                sf,
                store,
                registry,
                plan,
                document_id,
                presets=cfg.presets,
                batch_size=settings.index_batch_size,
                progress=ctx.progress,
            ),
        )
        session.refresh(outcome.entry)
        outcome.entry.job_id = job_id
        session.commit()
        response.status_code = 202
    session.refresh(outcome.entry)
    return IndexRequestResponse(
        index=_config_out(session, outcome.index),
        entry=_entry_out(outcome.entry, doc.filename),
        reused=outcome.reused,
        job_id=job_id,
    )


@router.get("/documents/{document_id}/indexes", response_model=list[IndexDocumentOut])
def document_indexes(
    document_id: str, session: Session = Depends(get_session)
) -> list[IndexDocumentOut]:
    doc = get_document_or_404(session, document_id)
    rows = session.scalars(
        select(IndexDocument)
        .where(IndexDocument.document_id == doc.id)
        .order_by(IndexDocument.updated_at.desc())
    )
    return [_entry_out(e, doc.filename) for e in rows]


@router.get("/indexes", response_model=list[IndexSummaryOut])
def list_indexes(
    session: Session = Depends(get_session), store: VectorStore = Depends(get_vector_store)
) -> list[IndexSummaryOut]:
    """All vector indexes with the metrics needed to compare embedding configurations."""
    indexes = session.scalars(select(VectorIndex).order_by(VectorIndex.created_at.desc()))
    return [_summary(session, store, i) for i in indexes]


@router.get("/indexes/{index_id}", response_model=IndexDetailOut)
def get_index(
    index_id: str,
    session: Session = Depends(get_session),
    store: VectorStore = Depends(get_vector_store),
) -> IndexDetailOut:
    index = session.get(VectorIndex, index_id)
    if index is None:
        raise NotFoundError("Index not found", details={"index_id": index_id})
    return _summary(session, store, index, detail=True)


@router.delete("/indexes/{index_id}", status_code=204)
def delete_index(
    index_id: str,
    session: Session = Depends(get_session),
    store: VectorStore = Depends(get_vector_store),
) -> None:
    """Drop the vector collection and its index records (chunks are kept)."""
    indexing.delete_index(session, store, index_id)


@router.get("/embeddings/providers", response_model=EmbeddingProvidersResponse)
def embedding_providers(
    settings: Settings = Depends(get_settings),
    registry: EmbeddingRegistry = Depends(get_embedding_registry),
) -> EmbeddingProvidersResponse:
    return EmbeddingProvidersResponse(
        device=settings.embedding_device,
        cache_enabled=settings.embedding_cache_enabled,
        providers=registry.status(),
    )
