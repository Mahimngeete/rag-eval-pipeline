"""Chunking orchestration: resolve config -> build source text -> split -> stats.

``run_chunking`` computes chunks without persisting them (Chunk Explorer previews).
``store_chunks`` persists them under a content-addressed chunking config, which
indexing reuses when the same config was already applied to the document.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailedError
from app.core.hashing import config_hash
from app.db.models import Chunk, ChunkingConfig, Document, DocumentPage, DocumentStatus
from app.services.chunking.params import SemanticParams, resolve_params
from app.services.chunking.recursive import split_recursive
from app.services.chunking.semantic import SemanticDiagnostics, split_semantic
from app.services.chunking.source import ChunkDraft, SourceText, build_source_text
from app.services.chunking.tokens import TOKENIZER_NAME, count_tokens
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.ingestion.cleaning import CLEANING_VERSION


@dataclass
class ChunkingResult:
    strategy: str
    config_id: str
    params: dict[str, Any]
    chunks: list[ChunkDraft]
    elapsed_ms: float
    diagnostics: SemanticDiagnostics | None = None
    stats: dict[str, Any] = field(default_factory=dict)


def chunking_config_id(strategy: str, params: dict[str, Any]) -> str:
    return config_hash(
        {"strategy": strategy, "params": params, "cleaning_version": CLEANING_VERSION}
    )


def source_text_for(session: Session, doc: Document) -> SourceText:
    pages = session.execute(
        select(DocumentPage.page_number, DocumentPage.clean_text)
        .where(DocumentPage.document_id == doc.id)
        .order_by(DocumentPage.page_number)
    ).all()
    return build_source_text(
        [(p.page_number, p.clean_text) for p in pages],
        paginated=bool((doc.metadata_ or {}).get("paginated", doc.file_type == "pdf")),
    )


def _stats(chunks: list[ChunkDraft]) -> dict[str, Any]:
    if not chunks:
        return {"count": 0}
    chars = [len(c.text) for c in chunks]
    toks = [c.token_count for c in chunks if c.token_count is not None]
    multi = sum(1 for c in chunks if len(c.pages) > 1)
    out: dict[str, Any] = {
        "count": len(chunks),
        "chars": {
            "min": min(chars),
            "max": max(chars),
            "mean": round(statistics.fmean(chars), 1),
            "median": statistics.median(chars),
            "total": sum(chars),
        },
        "multi_page_chunks": multi,
        "tokenizer": TOKENIZER_NAME,
    }
    if toks and len(toks) == len(chunks):
        out["tokens"] = {
            "min": min(toks),
            "max": max(toks),
            "mean": round(statistics.fmean(toks), 1),
            "total": sum(toks),
        }
    return out


def ensure_chunkable(doc: Document) -> None:
    if doc.status not in DocumentStatus.USABLE:
        raise ValidationFailedError(
            f"Document is not ready for chunking (status: {doc.status})",
            code="document_not_ready",
            details={"status": doc.status, "error": doc.error},
        )


def run_chunking(
    session: Session,
    doc: Document,
    strategy: str,
    overrides: dict[str, Any] | None,
    *,
    presets: dict[str, Any],
    default_embedding: str | None,
    embeddings: EmbeddingRegistry,
) -> ChunkingResult:
    ensure_chunkable(doc)
    try:
        params = resolve_params(strategy, overrides, presets, default_embedding)
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        raise ValidationFailedError(
            "Invalid chunking parameters",
            code="invalid_chunking_params",
            details={"errors": _errors(exc)},
        ) from exc

    source = source_text_for(session, doc)
    t0 = time.perf_counter()
    diag = None
    if isinstance(params, SemanticParams):
        provider = embeddings.get(params.embedding.provider, params.embedding.model)
        chunks, diag = split_semantic(source, params, provider)
    else:
        chunks = split_recursive(
            source,
            chunk_size=params.chunk_size,
            chunk_overlap=params.chunk_overlap,
            separators=params.separators,
        )
    for c in chunks:
        c.token_count = count_tokens(c.text)
    elapsed = (time.perf_counter() - t0) * 1000

    dumped = params.model_dump()
    return ChunkingResult(
        strategy=strategy,
        config_id=chunking_config_id(strategy, dumped),
        params=dumped,
        chunks=chunks,
        elapsed_ms=round(elapsed, 1),
        diagnostics=diag,
        stats=_stats(chunks),
    )


def _errors(exc: Exception) -> list[dict[str, Any]]:
    if hasattr(exc, "errors"):
        return [{"loc": list(e.get("loc", [])), "msg": e.get("msg")} for e in exc.errors()]
    return [{"msg": str(exc)}]


def chunk_id(document_id: str, config_id: str, index: int) -> str:
    return config_hash({"d": document_id, "c": config_id, "i": index}, length=32)


def store_chunks(
    session: Session, doc: Document, result: ChunkingResult, *, force: bool = False
) -> tuple[int, bool]:
    """Persist chunks; returns ``(count, created)``. Reuses an identical existing chunk set."""
    existing = session.scalar(
        select(func.count())
        .select_from(Chunk)
        .where(Chunk.document_id == doc.id, Chunk.chunking_config_id == result.config_id)
    )
    if existing and not force:
        return existing, False
    if session.get(ChunkingConfig, result.config_id) is None:
        session.add(
            ChunkingConfig(id=result.config_id, strategy=result.strategy, params=result.params)
        )
        session.flush()
    session.execute(
        delete(Chunk).where(
            Chunk.document_id == doc.id, Chunk.chunking_config_id == result.config_id
        )
    )
    for c in result.chunks:
        session.add(
            Chunk(
                id=chunk_id(doc.id, result.config_id, c.index),
                document_id=doc.id,
                chunking_config_id=result.config_id,
                chunk_index=c.index,
                text=c.text,
                page_start=c.page_start,
                page_end=c.page_end,
                pages=c.pages,
                char_count=len(c.text),
                token_count=c.token_count,
                metadata_={
                    "char_start": c.char_start,
                    "char_end": c.char_end,
                    "strategy": result.strategy,
                    "cleaning_version": CLEANING_VERSION,
                },
            )
        )
    session.commit()
    return len(result.chunks), True
