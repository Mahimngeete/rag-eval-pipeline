"""Chunking / embedding configurations, vector indexes and chunks.

IDs of configs and indexes are content hashes of their parameters, so an identical
configuration always maps to the same row and the same Chroma collection (reuse,
no re-embedding).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utcnow


class ChunkingConfig(Base):
    __tablename__ = "chunking_configs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # config hash
    strategy: Mapped[str] = mapped_column(String(32), index=True)  # fixed | large | semantic
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EmbeddingConfig(Base):
    __tablename__ = "embedding_configs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # config hash
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    dimension: Mapped[int] = mapped_column(Integer)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class VectorIndex(Base):
    """One Chroma collection = one (chunking config x embedding config x distance)."""

    __tablename__ = "vector_indexes"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # config hash
    chunking_config_id: Mapped[str] = mapped_column(ForeignKey("chunking_configs.id"), index=True)
    embedding_config_id: Mapped[str] = mapped_column(ForeignKey("embedding_configs.id"), index=True)
    distance_metric: Mapped[str] = mapped_column(String(16))  # cosine | l2 | ip
    collection_name: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class IndexDocument(Base):
    """Indexing state of one document inside one vector index (prevents duplicates)."""

    __tablename__ = "index_documents"
    __table_args__ = (UniqueConstraint("index_id", "document_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    index_id: Mapped[str] = mapped_column(
        ForeignKey("vector_indexes.id", ondelete="CASCADE"), index=True
    )
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[str] = mapped_column(String(16), default="pending")
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    embed_ms: Mapped[float | None] = mapped_column(nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    # Timings and counters for embedding comparison: chunk_ms, embed_ms, store_ms,
    # cache_hits, cache_misses, batches, chunks_reused.
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class IndexStatus:
    QUEUED = "queued"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"
    ACTIVE = (QUEUED, INDEXING)


class EmbeddingCacheEntry(Base):
    """Content-addressed embedding cache: key = hash(embedding config, kind, text).

    Avoids recomputing (and re-paying for) identical embeddings across re-indexing,
    semantic-chunking previews and repeated queries. Vectors are float32 bytes.
    """

    __tablename__ = "embedding_cache"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    embedding_config_id: Mapped[str] = mapped_column(String(32), index=True)
    kind: Mapped[str] = mapped_column(String(8))  # document | query
    dimension: Mapped[int] = mapped_column(Integer)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("document_id", "chunking_config_id", "chunk_index"),)

    id: Mapped[str] = mapped_column(String(32), primary_key=True)  # deterministic hash
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    chunking_config_id: Mapped[str] = mapped_column(ForeignKey("chunking_configs.id"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pages: Mapped[list[int]] = mapped_column(JSON, default=list)
    char_count: Mapped[int] = mapped_column(Integer)
    token_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
