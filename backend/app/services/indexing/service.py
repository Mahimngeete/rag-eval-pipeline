"""Indexing: document -> chunks -> embeddings -> vector collection.

Index identity is content-addressed:

    chunking_config_id = hash(strategy, params, cleaning_version)
    embedding_config_id = hash(provider, model, dimension, params)
    index_id           = hash(chunking_config_id, embedding_config_id, distance)

so an identical request always resolves to the same index and collection. A document
already indexed there (and whose vectors are actually present) is reused without
chunking or embedding anything. Partial failures roll back the document's vectors in
that collection, so an index never contains half a document.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import structlog
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.errors import AppError, ConflictError, NotFoundError, ValidationFailedError
from app.core.hashing import config_hash
from app.core.secrets import redact
from app.db.base import utcnow
from app.db.models import (
    Chunk,
    ChunkingConfig,
    Document,
    EmbeddingConfig,
    Experiment,
    IndexDocument,
    IndexStatus,
    VectorIndex,
)
from app.services.chunking.params import resolve_params
from app.services.chunking.service import (
    chunking_config_id,
    ensure_chunkable,
    run_chunking,
    store_chunks,
)
from app.services.embeddings.base import EmbeddingProvider, EmbeddingSpec, validate_vectors
from app.services.embeddings.cache import CachedEmbeddingProvider
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.vectorstore.chroma import DISTANCES, CollectionSpec, VectorStore

log = structlog.get_logger(__name__)


@dataclass
class IndexPlan:
    chunking_strategy: str
    chunking_params: dict[str, Any]
    chunking_config_id: str
    embedding: EmbeddingSpec
    embedding_config_id: str
    distance: str
    index_id: str

    @property
    def collection_name(self) -> str:
        return f"rb_{self.index_id}"

    def collection_spec(self) -> CollectionSpec:
        return CollectionSpec(
            name=self.collection_name,
            dimension=self.embedding.dimension,
            distance=self.distance,
            metadata={
                "index_id": self.index_id,
                "chunking_config_id": self.chunking_config_id,
                "chunking_strategy": self.chunking_strategy,
                "embedding_config_id": self.embedding_config_id,
                "embedding_provider": self.embedding.provider,
                "embedding_model": self.embedding.model,
            },
        )


def index_id_for(chunking_cfg_id: str, embedding_cfg_id: str, distance: str) -> str:
    return config_hash(
        {"chunking": chunking_cfg_id, "embedding": embedding_cfg_id, "distance": distance}
    )


def spec_for_index(session: Session, index: VectorIndex) -> CollectionSpec:
    emb = session.get(EmbeddingConfig, index.embedding_config_id)
    chunk_cfg = session.get(ChunkingConfig, index.chunking_config_id)
    assert emb is not None and chunk_cfg is not None
    return IndexPlan(
        chunk_cfg.strategy,
        chunk_cfg.params,
        chunk_cfg.id,
        EmbeddingSpec(emb.provider, emb.model, emb.dimension, emb.params),
        emb.id,
        index.distance_metric,
        index.id,
    ).collection_spec()


def plan_index(
    *,
    chunking: dict[str, Any],
    embedding: dict[str, str],
    distance: str,
    presets: dict[str, Any],
    default_embedding: str | None,
    registry: EmbeddingRegistry,
) -> tuple[IndexPlan, EmbeddingProvider]:
    if distance not in DISTANCES:
        raise ValidationFailedError(
            f"Unsupported distance metric '{distance}'", code="invalid_distance_metric"
        )
    strategy = chunking.get("strategy", "")
    try:
        params = resolve_params(strategy, chunking.get("params"), presets, default_embedding)
    except ValueError as exc:
        raise ValidationFailedError(
            "Invalid chunking parameters",
            code="invalid_chunking_params",
            details={"error": str(exc)},
        ) from exc
    dumped = params.model_dump()
    provider = registry.get(embedding["provider"], embedding["model"])
    spec = provider.spec
    cc_id = chunking_config_id(strategy, dumped)
    plan = IndexPlan(
        strategy,
        dumped,
        cc_id,
        spec,
        spec.config_id,
        distance,
        index_id_for(cc_id, spec.config_id, distance),
    )
    return plan, provider


def ensure_index_rows(session: Session, plan: IndexPlan) -> VectorIndex:
    """Create config + index rows if missing (idempotent, race-tolerant)."""

    def add_if_missing(row_cls, pk, /, **values) -> None:  # noqa: ANN001
        if session.get(row_cls, pk) is None:
            session.add(row_cls(id=pk, **values))
            try:
                session.commit()
            except IntegrityError:
                session.rollback()

    add_if_missing(
        ChunkingConfig,
        plan.chunking_config_id,
        strategy=plan.chunking_strategy,
        params=plan.chunking_params,
    )
    e = plan.embedding
    add_if_missing(
        EmbeddingConfig,
        plan.embedding_config_id,
        provider=e.provider,
        model=e.model,
        dimension=e.dimension,
        params=e.params,
    )
    add_if_missing(
        VectorIndex,
        plan.index_id,
        chunking_config_id=plan.chunking_config_id,
        embedding_config_id=plan.embedding_config_id,
        distance_metric=plan.distance,
        collection_name=plan.collection_name,
    )
    index = session.get(VectorIndex, plan.index_id)
    assert index is not None
    return index


@dataclass
class IndexRequestOutcome:
    index: VectorIndex
    entry: IndexDocument
    reused: bool


def request_indexing(
    session: Session, store: VectorStore, doc: Document, plan: IndexPlan, *, force: bool
) -> IndexRequestOutcome:
    """Decide reuse vs (re)index and mark the entry queued. Caller submits the job."""
    ensure_chunkable(doc)
    index = ensure_index_rows(session, plan)
    entry = session.scalar(
        select(IndexDocument).where(
            IndexDocument.index_id == index.id, IndexDocument.document_id == doc.id
        )
    )
    in_progress = ConflictError(
        "This document is already being indexed with this configuration",
        details={"index_id": index.id},
    )
    if entry is not None and entry.status in IndexStatus.ACTIVE:
        raise in_progress
    if entry is not None and entry.status == IndexStatus.INDEXED and not force:
        present = store.count(index.collection_name, doc.id)
        if present == entry.chunk_count and present > 0:
            return IndexRequestOutcome(index, entry, reused=True)
        log.warning(
            "index_entry_inconsistent",
            index_id=index.id,
            document_id=doc.id,
            expected=entry.chunk_count,
            present=present,
        )
    if entry is None:
        entry = IndexDocument(index_id=index.id, document_id=doc.id)
        session.add(entry)
    entry.status, entry.error = IndexStatus.QUEUED, None
    try:
        session.commit()
    except IntegrityError as exc:  # an identical request added the entry first
        session.rollback()
        raise in_progress from exc
    return IndexRequestOutcome(index, entry, reused=False)


def _chunks_for(
    session: Session,
    doc: Document,
    plan: IndexPlan,
    *,
    presets: dict[str, Any],
    registry: EmbeddingRegistry,
) -> tuple[list[Chunk], bool]:
    """Stored chunks for (document, chunking config), computing them only if absent."""

    def load() -> list[Chunk]:
        return list(
            session.scalars(
                select(Chunk)
                .where(
                    Chunk.document_id == doc.id,
                    Chunk.chunking_config_id == plan.chunking_config_id,
                )
                .order_by(Chunk.chunk_index)
            )
        )

    existing = load()
    if existing:
        return existing, True
    result = run_chunking(
        session,
        doc,
        plan.chunking_strategy,
        plan.chunking_params,
        presets=presets,
        default_embedding=None,
        embeddings=registry,
    )
    if result.config_id != plan.chunking_config_id:
        raise RuntimeError("chunking config id drifted between plan and execution")
    store_chunks(session, doc, result)
    return load(), False


def run_index_job(
    sf: sessionmaker[Session],
    store: VectorStore,
    registry: EmbeddingRegistry,
    plan: IndexPlan,
    doc_id: str,
    *,
    presets: dict[str, Any],
    batch_size: int,
    progress=None,  # noqa: ANN001 - JobContext.progress
) -> dict[str, Any]:
    spec = plan.collection_spec()
    with sf() as s:
        doc = s.get(Document, doc_id)
        entry = s.scalar(
            select(IndexDocument).where(
                IndexDocument.index_id == plan.index_id, IndexDocument.document_id == doc_id
            )
        )
        assert doc is not None and entry is not None
        prev_stats = dict(entry.stats or {})
        entry.status = IndexStatus.INDEXING
        s.commit()
        stats: dict[str, Any] = {"cache_hits": 0, "cache_misses": 0, "batches": 0}
        cached = False
        try:
            provider = registry.get(plan.embedding.provider, plan.embedding.model)
            cached = isinstance(provider, CachedEmbeddingProvider)
            t0 = time.perf_counter()
            chunks, reused_chunks = _chunks_for(s, doc, plan, presets=presets, registry=registry)
            stats["chunk_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            stats["chunks_reused"] = reused_chunks
            if not chunks:
                raise ValidationFailedError("Chunking produced no chunks", code="no_chunks")

            store.delete_document(spec.name, doc_id)  # re-index replaces, never duplicates
            embed_ms = store_ms = load_ms = 0.0
            if not cached:  # the cache wrapper loads lazily, only if something is embedded
                t_load = time.perf_counter()
                provider.warm()
                load_ms = (time.perf_counter() - t_load) * 1000
            total = len(chunks)
            if progress:
                progress(0, total)
            for i in range(0, total, batch_size):
                batch = chunks[i : i + batch_size]
                t1 = time.perf_counter()
                vectors = provider.embed_documents([c.text for c in batch])
                vectors = validate_vectors(
                    vectors, expected_count=len(batch), dimension=spec.dimension, source="embedding"
                )
                elapsed = (time.perf_counter() - t1) * 1000
                if cached:
                    st = provider.last_stats
                    stats["cache_hits"] += st.hits
                    stats["cache_misses"] += st.misses
                    load_ms += st.load_ms
                    elapsed -= st.load_ms  # model loading is not embedding time
                embed_ms += elapsed
                t2 = time.perf_counter()
                store.upsert(
                    spec,
                    [c.id for c in batch],
                    vectors,
                    [c.text for c in batch],
                    [
                        {
                            "document_id": doc_id,
                            "chunk_index": c.chunk_index,
                            "page_start": c.page_start if c.page_start is not None else -1,
                            "page_end": c.page_end if c.page_end is not None else -1,
                            "pages": c.pages or [-1],
                            "chunking_config_id": plan.chunking_config_id,
                            "filename": doc.filename,
                        }
                        for c in batch
                    ],
                )
                store_ms += (time.perf_counter() - t2) * 1000
                stats["batches"] += 1
                if progress:
                    progress(min(i + batch_size, total), total)

            present = store.count(spec.name, doc_id)
            if present != total:
                raise RuntimeError(f"vector count mismatch after indexing: {present} != {total}")
            stats.update(
                embed_ms=round(embed_ms, 1),
                store_ms=round(store_ms, 1),
                model_load_ms=round(load_ms, 1),
            )
            # Speed measurement for embedding comparison: only chunks actually sent to the
            # model count. A run served entirely from cache keeps the last real measurement.
            computed = stats["cache_misses"] if cached else total
            if computed:
                stats["measured_embed_ms"], stats["measured_chunks"] = stats["embed_ms"], computed
            elif prev_stats.get("measured_chunks"):
                stats["measured_embed_ms"] = prev_stats["measured_embed_ms"]
                stats["measured_chunks"] = prev_stats["measured_chunks"]
                stats["measurement_from_previous_run"] = True
            entry.status, entry.chunk_count, entry.embed_ms = (
                IndexStatus.INDEXED,
                total,
                stats["embed_ms"],
            )
            entry.stats, entry.error, entry.updated_at = stats, None, utcnow()
            s.commit()
            log.info("document_indexed", index_id=plan.index_id, document_id=doc_id, chunks=total)
            return {"index_id": plan.index_id, "document_id": doc_id, "chunks": total, **stats}
        except Exception as exc:
            s.rollback()
            try:
                store.delete_document(spec.name, doc_id)  # no half-indexed documents
            except AppError:
                log.warning("index_cleanup_failed", index_id=plan.index_id, document_id=doc_id)
            entry = s.scalar(
                select(IndexDocument).where(
                    IndexDocument.index_id == plan.index_id, IndexDocument.document_id == doc_id
                )
            )
            msg = redact(
                exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
            )[:2000]
            if entry is not None:
                entry.status, entry.error = IndexStatus.FAILED, msg
                entry.chunk_count = 0
                entry.stats = {**stats, "error_code": getattr(exc, "code", type(exc).__name__)}
                s.commit()
            log.warning(
                "document_index_failed",
                index_id=plan.index_id,
                document_id=doc_id,
                error_type=type(exc).__name__,
            )
            return {
                "index_id": plan.index_id,
                "document_id": doc_id,
                "error": msg,
                "_status": "failed",
            }


def purge_document_vectors(session: Session, store: VectorStore, doc_id: str) -> int:
    """Remove a document's vectors from every index (before delete / re-processing)."""
    rows = session.execute(
        select(IndexDocument, VectorIndex.collection_name)
        .join(VectorIndex, VectorIndex.id == IndexDocument.index_id)
        .where(IndexDocument.document_id == doc_id)
    ).all()
    for entry, collection in rows:
        if entry.status in IndexStatus.ACTIVE:
            raise ConflictError("The document is being indexed; try again when it finishes")
        store.delete_document(collection, doc_id)
    session.execute(delete(IndexDocument).where(IndexDocument.document_id == doc_id))
    session.commit()
    return len(rows)


def delete_index(session: Session, store: VectorStore, index_id: str) -> None:
    index = session.get(VectorIndex, index_id)
    if index is None:
        raise NotFoundError("Index not found", details={"index_id": index_id})
    active = session.scalar(
        select(IndexDocument.id).where(
            IndexDocument.index_id == index_id, IndexDocument.status.in_(IndexStatus.ACTIVE)
        )
    )
    if active:
        raise ConflictError("Index has documents being indexed; try again when they finish")
    used = session.scalar(
        select(func.count()).select_from(Experiment).where(Experiment.index_id == index_id)
    )
    if used:
        raise ConflictError(
            f"The index is used by {used} experiment(s); delete those first so that recorded "
            "results stay reproducible",
            code="index_in_use",
            details={"experiments": used},
        )
    store.drop(index.collection_name)
    session.delete(index)  # index_documents cascade
    session.commit()


def mark_interrupted_indexing(sf: sessionmaker[Session]) -> int:
    with sf() as s:
        rows = list(
            s.scalars(select(IndexDocument).where(IndexDocument.status.in_(IndexStatus.ACTIVE)))
        )
        for r in rows:
            r.status, r.error = IndexStatus.FAILED, "Interrupted by a restart; index again"
        s.commit()
        return len(rows)
