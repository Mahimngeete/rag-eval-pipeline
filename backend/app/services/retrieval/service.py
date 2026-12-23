"""Retrieval over one vector index: dense, BM25 or hybrid (RRF), optional reranking.

Every candidate keeps every score it received (dense similarity/rank, BM25 score/rank,
RRF score/rank, rerank score/rank), so the Playground and evaluation can show *why* a
chunk was selected. Nothing is re-scored silently.

Similarity: all stored vectors are L2-normalised, so cosine similarity is recovered from
Chroma's distance as ``1 - d`` (cosine / ip spaces) or ``1 - d / 2`` (squared L2).
The similarity threshold applies to that dense similarity. In hybrid mode BM25-only
candidates get their dense similarity computed from the stored vectors so the threshold
applies uniformly; in BM25 mode there is no dense score and the threshold is not used.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError, ValidationFailedError
from app.core.model_registry import ModelRegistry, split_ref
from app.db.models import Chunk, Document, IndexDocument, IndexStatus, VectorIndex
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.indexing.service import spec_for_index
from app.services.retrieval.bm25 import BM25Index, tokenize
from app.services.retrieval.fusion import rrf
from app.services.retrieval.rerank import Reranker
from app.services.vectorstore.chroma import VectorStore

Method = Literal["dense", "bm25", "hybrid"]


class RerankConfig(BaseModel):
    enabled: bool = True
    provider: str | None = None
    model: str | None = None
    candidate_count: int = Field(20, ge=1, le=200)


class RetrievalConfig(BaseModel):
    method: Method = "hybrid"
    top_k: int = Field(5, ge=1, le=50)
    candidate_k: int = Field(20, ge=1, le=200)
    similarity_threshold: float | None = Field(None, ge=-1.0, le=1.0)
    rrf_k: int = Field(60, ge=1, le=1000)
    dense_weight: float = Field(1.0, ge=0, le=10)
    bm25_weight: float = Field(1.0, ge=0, le=10)
    document_ids: list[str] | None = None
    rerank: RerankConfig = Field(default_factory=RerankConfig)

    @model_validator(mode="after")
    def _check(self) -> RetrievalConfig:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be >= top_k")
        if self.rerank.enabled and self.rerank.candidate_count < self.top_k:
            raise ValueError("rerank.candidate_count must be >= top_k")
        if self.method == "hybrid" and self.dense_weight == 0 and self.bm25_weight == 0:
            raise ValueError("hybrid retrieval needs a non-zero dense or BM25 weight")
        if self.document_ids is not None and not self.document_ids:
            raise ValueError("document_ids must be null (all) or a non-empty list")
        return self


def resolve_retrieval_config(
    presets: dict[str, Any], overrides: dict[str, Any] | None, default_reranker: str | None
) -> RetrievalConfig:
    """Presets (configs/presets.yaml) <- request overrides. Raises ValidationFailedError."""
    p = dict(presets.get("retrieval") or {})
    hybrid = p.pop("hybrid", {}) or {}
    rerank = dict(p.pop("rerank", {}) or {})
    base: dict[str, Any] = {**p, **hybrid}
    base.pop("distance_metric", None)
    ref = split_ref(default_reranker)
    if ref:
        rerank.setdefault("provider", ref[0])
        rerank.setdefault("model", ref[1])
    merged = {**base, "rerank": rerank}
    for k, v in (overrides or {}).items():
        if k == "rerank" and isinstance(v, dict):
            merged["rerank"] = {**rerank, **{kk: vv for kk, vv in v.items() if vv is not None}}
        elif v is not None or k in ("similarity_threshold", "document_ids"):
            merged[k] = v
    try:
        return RetrievalConfig.model_validate(merged)
    except ValueError as exc:
        raise ValidationFailedError(
            "Invalid retrieval configuration",
            code="invalid_retrieval_config",
            details={"error": str(exc)},
        ) from exc


@dataclass
class Candidate:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    pages: list[int]
    page_start: int | None
    page_end: int | None
    retrieved_by: list[str] = field(default_factory=list)
    dense_rank: int | None = None
    dense_similarity: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    bm25_matched_terms: list[str] = field(default_factory=list)
    fused_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None
    final_rank: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievalResult:
    query: str
    config: dict[str, Any]
    index: dict[str, Any]
    results: list[Candidate]
    candidates: list[Candidate]  # everything ranked before the final cut (for inspection)
    timings_ms: dict[str, float]
    stages: dict[str, Any]
    notes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "config": self.config,
            "index": self.index,
            "results": [c.as_dict() for c in self.results],
            "candidates": [c.as_dict() for c in self.candidates],
            "timings_ms": self.timings_ms,
            "stages": self.stages,
            "notes": self.notes,
        }


# ----------------------------------------------------------------------------- BM25 cache


class _BM25Cache:
    """BM25 indexes keyed by (index id, document set, indexed-at signature)."""

    def __init__(self, size: int = 8) -> None:
        self._items: OrderedDict[tuple, tuple[BM25Index, list[str]]] = OrderedDict()
        self._lock = threading.Lock()
        self.size = size

    def get(self, key: tuple, build):  # noqa: ANN001, ANN201
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key], True
        value = build()
        with self._lock:
            self._items[key] = value
            while len(self._items) > self.size:
                self._items.popitem(last=False)
        return value, False


BM25_CACHE = _BM25Cache()


# ----------------------------------------------------------------------------- helpers


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _similarity(distance: float, metric: str) -> float:
    return 1.0 - distance / 2.0 if metric == "l2" else 1.0 - distance


def _indexed_documents(session: Session, index: VectorIndex) -> dict[str, IndexDocument]:
    rows = session.scalars(
        select(IndexDocument).where(
            IndexDocument.index_id == index.id, IndexDocument.status == IndexStatus.INDEXED
        )
    )
    return {r.document_id: r for r in rows}


def _candidate(chunk: Chunk, filename: str) -> Candidate:
    return Candidate(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        filename=filename,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        pages=list(chunk.pages or []),
        page_start=chunk.page_start,
        page_end=chunk.page_end,
    )


def get_index_or_404(session: Session, index_id: str) -> VectorIndex:
    index = session.get(VectorIndex, index_id)
    if index is None:
        raise NotFoundError("Index not found", details={"index_id": index_id})
    return index


# ----------------------------------------------------------------------------- retrieve


def retrieve(
    session: Session,
    store: VectorStore,
    embeddings: EmbeddingRegistry,
    rerankers: ModelRegistry[Reranker],
    *,
    index_id: str,
    query: str,
    config: RetrievalConfig,
) -> RetrievalResult:
    query = query.strip()
    if not query:
        raise ValidationFailedError("The question is empty", code="empty_query")
    t_total = time.perf_counter()
    index = get_index_or_404(session, index_id)
    spec = spec_for_index(session, index)
    indexed = _indexed_documents(session, index)
    if not indexed:
        raise ValidationFailedError(
            "No documents are indexed in this index yet",
            code="index_empty",
            details={"index_id": index_id},
        )
    doc_ids = sorted(indexed)
    if config.document_ids is not None:
        missing = sorted(set(config.document_ids) - set(indexed))
        if missing:  # never silently search a different document set than requested
            raise ValidationFailedError(
                "Some selected documents are not indexed in this index",
                code="documents_not_indexed",
                details={"document_ids": missing, "index_id": index_id},
            )
        doc_ids = sorted(set(config.document_ids))
    filenames = dict(
        session.execute(
            select(Document.id, Document.filename).where(Document.id.in_(doc_ids))
        ).all()
    )
    where = {"document_id": {"$in": doc_ids}} if config.document_ids is not None else None

    timings: dict[str, float] = {}
    stages: dict[str, Any] = {}
    notes: list[str] = []
    by_id: dict[str, Candidate] = {}
    chunk_rows: dict[str, Chunk] = {}

    def load_chunks(ids: list[str]) -> None:
        need = [i for i in ids if i not in chunk_rows]
        if need:
            for c in session.scalars(select(Chunk).where(Chunk.id.in_(need))):
                chunk_rows[c.id] = c

    def cand(chunk_id: str) -> Candidate | None:
        if chunk_id not in by_id:
            row = chunk_rows.get(chunk_id)
            if row is None:
                return None
            by_id[chunk_id] = _candidate(row, filenames.get(row.document_id, row.document_id))
        return by_id[chunk_id]

    emb_provider, emb_model = index_embedding(session, index)
    use_dense = config.method in ("dense", "hybrid")
    use_bm25 = config.method in ("bm25", "hybrid")
    qvec: list[float] | None = None
    dense_ids: list[str] = []
    bm25_ids: list[str] = []

    if use_dense:
        provider = embeddings.get(emb_provider, emb_model)
        t0 = time.perf_counter()
        qvec = provider.embed_query(query)
        timings["query_embedding"] = _ms(t0)
        t0 = time.perf_counter()
        n = min(config.candidate_k, sum(e.chunk_count for d, e in indexed.items() if d in doc_ids))
        hits = store.query(spec, qvec, max(n, 1), where=where) if n else []
        timings["dense_search"] = _ms(t0)
        load_chunks([h.id for h in hits])
        dropped = 0
        rank = 0
        for h in hits:
            sim = _similarity(h.distance, spec.distance)
            if config.similarity_threshold is not None and sim < config.similarity_threshold:
                dropped += 1
                continue
            c = cand(h.id)
            if c is None:
                continue
            rank += 1
            c.dense_rank, c.dense_similarity = rank, round(sim, 6)
            c.retrieved_by.append("dense")
            dense_ids.append(c.chunk_id)
        stages["dense"] = {
            "returned": len(hits),
            "kept": len(dense_ids),
            "below_threshold": dropped,
            "distance_metric": spec.distance,
        }

    if use_bm25:
        t0 = time.perf_counter()
        sig = tuple(
            (d, indexed[d].updated_at.isoformat() if indexed[d].updated_at else "") for d in doc_ids
        )
        key = (index.id, sig)

        def build() -> tuple[BM25Index, list[str]]:
            rows = list(
                session.scalars(
                    select(Chunk)
                    .where(
                        Chunk.chunking_config_id == index.chunking_config_id,
                        Chunk.document_id.in_(doc_ids),
                    )
                    .order_by(Chunk.document_id, Chunk.chunk_index)
                )
            )
            return BM25Index([r.text for r in rows]), [r.id for r in rows]

        (bm, ids), cached = BM25_CACHE.get(key, build)
        timings["bm25_index"] = _ms(t0)
        t0 = time.perf_counter()
        hits = bm.search(query, config.candidate_k)
        timings["bm25_search"] = _ms(t0)
        load_chunks([ids[h.index] for h in hits])
        for rank, h in enumerate(hits, start=1):
            c = cand(ids[h.index])
            if c is None:
                continue
            c.bm25_rank, c.bm25_score = rank, round(h.score, 6)
            c.bm25_matched_terms = list(h.matched_terms)
            c.retrieved_by.append("bm25")
            bm25_ids.append(c.chunk_id)
        terms = list(dict.fromkeys(tokenize(query)))
        stages["bm25"] = {
            "corpus_chunks": bm.n,
            "returned": len(bm25_ids),
            "index_cached": cached,
            "query_terms": [
                {"term": t, "idf": round(bm.idf(t), 4), "in_corpus": bm.idf(t) > 0} for t in terms
            ],
        }
        if not terms:
            notes.append("The question has no searchable keywords for BM25 (only stop words).")

    # ---- ranking (and fusion)
    if config.method == "hybrid":
        t0 = time.perf_counter()
        fused = rrf(
            {"dense": dense_ids, "bm25": bm25_ids},
            k=config.rrf_k,
            weights={"dense": config.dense_weight, "bm25": config.bm25_weight},
        )
        # Dense similarity for BM25-only candidates, from the stored vectors.
        missing = [f.id for f in fused if by_id[f.id].dense_similarity is None]
        if missing and qvec is not None:
            vecs = store.get_embeddings(spec.name, missing)
            q = np.asarray(qvec)
            for cid, v in vecs.items():
                by_id[cid].dense_similarity = round(float(np.dot(q, np.asarray(v))), 6)
        ranked = []
        dropped = 0
        for f in fused:
            c = by_id[f.id]
            if (
                config.similarity_threshold is not None
                and c.dense_similarity is not None
                and c.dense_similarity < config.similarity_threshold
            ):
                dropped += 1
                continue
            c.rrf_score = round(f.score, 8)
            ranked.append(c)
        for i, c in enumerate(ranked, start=1):
            c.fused_rank = i
        timings["fusion"] = _ms(t0)
        stages["fusion"] = {
            "method": "rrf",
            "k": config.rrf_k,
            "weights": {"dense": config.dense_weight, "bm25": config.bm25_weight},
            "dense_only": sum(1 for c in ranked if c.retrieved_by == ["dense"]),
            "bm25_only": sum(1 for c in ranked if c.retrieved_by == ["bm25"]),
            "both": sum(1 for c in ranked if len(c.retrieved_by) == 2),
            "bm25_only_below_threshold": dropped,
        }
    elif config.method == "dense":
        ranked = [by_id[i] for i in dense_ids]
    else:
        ranked = [by_id[i] for i in bm25_ids]
        if config.similarity_threshold is not None:
            notes.append(
                "Similarity threshold not applied: BM25 retrieval has no dense similarity."
            )

    # ---- reranking
    if config.rerank.enabled and ranked:
        if not config.rerank.provider or not config.rerank.model:
            raise ValidationFailedError(
                "Reranking is enabled but no reranker model is configured",
                code="reranker_not_configured",
            )
        reranker = rerankers.get(config.rerank.provider, config.rerank.model)
        pool = ranked[: config.rerank.candidate_count]
        t0 = time.perf_counter()
        reranker.warm()
        timings["reranker_load"] = _ms(t0)
        t0 = time.perf_counter()
        scores = reranker.score(query, [c.text for c in pool])
        timings["rerank"] = _ms(t0)
        for c, s in zip(pool, scores, strict=True):
            c.rerank_score = round(s, 6)
        order = sorted(pool, key=lambda c: (-c.rerank_score, ranked.index(c)))
        for i, c in enumerate(order, start=1):
            c.rerank_rank = i
        stages["rerank"] = {
            "provider": reranker.provider,
            "model": reranker.model,
            "scored": len(pool),
            "moved": sum(1 for i, c in enumerate(order) if pool.index(c) != i),
        }
        final_pool = order
    else:
        final_pool = ranked
        stages["rerank"] = {"enabled": False}

    results = final_pool[: config.top_k]
    for i, c in enumerate(results, start=1):
        c.final_rank = i
    if not results:
        notes.append(
            "No chunk passed retrieval"
            + (
                f" (similarity threshold {config.similarity_threshold})"
                if config.similarity_threshold is not None
                else ""
            )
            + "."
        )
    timings["total"] = _ms(t_total)
    return RetrievalResult(
        query=query,
        config=config.model_dump(),
        index={
            "index_id": index.id,
            "collection_name": index.collection_name,
            "embedding_provider": emb_provider,
            "embedding_model": emb_model,
            "distance_metric": spec.distance,
            "chunking_config_id": index.chunking_config_id,
            "documents_searched": doc_ids,
        },
        results=results,
        candidates=final_pool,
        timings_ms=timings,
        stages=stages,
        notes=notes,
    )


def index_embedding(session: Session, index: VectorIndex) -> tuple[str, str]:
    from app.db.models import EmbeddingConfig

    ec = session.get(EmbeddingConfig, index.embedding_config_id)
    assert ec is not None
    return ec.provider, ec.model
