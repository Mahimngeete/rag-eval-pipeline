from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChunkingSelection(BaseModel):
    strategy: Literal["fixed", "large", "semantic"] = "fixed"
    params: dict[str, Any] | None = None


class EmbeddingSelection(BaseModel):
    provider: str = Field(..., examples=["fastembed"])
    model: str = Field(..., examples=["BAAI/bge-small-en-v1.5"])


class IndexRequest(BaseModel):
    chunking: ChunkingSelection = Field(default_factory=ChunkingSelection)
    embedding: EmbeddingSelection
    distance_metric: Literal["cosine", "l2", "ip"] = "cosine"
    force: bool = Field(False, description="Re-index even if this configuration is complete")


class IndexConfigOut(BaseModel):
    index_id: str
    collection_name: str
    distance_metric: str
    chunking_config_id: str
    chunking_strategy: str
    chunking_params: dict[str, Any]
    embedding_config_id: str
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    embedding_params: dict[str, Any]
    created_at: datetime


class IndexDocumentOut(BaseModel):
    index_id: str
    document_id: str
    filename: str | None = None
    status: str
    chunk_count: int
    embed_ms: float | None
    stats: dict[str, Any]
    error: str | None
    job_id: str | None
    updated_at: datetime


class IndexRequestResponse(BaseModel):
    index: IndexConfigOut
    entry: IndexDocumentOut
    reused: bool = Field(description="True: identical config already indexed; nothing recomputed")
    job_id: str | None


class IndexSummaryOut(IndexConfigOut):
    """Index configuration plus the measurements used to compare embedding models."""

    documents_indexed: int
    documents_failed: int
    documents_in_progress: int
    chunks_indexed: int
    vectors_in_store: int
    total_embed_ms: float
    embed_ms_per_chunk: float | None = Field(
        description="Embedding latency per chunk actually computed by the model (cache hits "
        "and model loading excluded); None until something was embedded"
    )
    measured_chunks: int
    cache_hits: int
    cache_misses: int


class IndexDetailOut(IndexSummaryOut):
    documents: list[IndexDocumentOut]


class EmbeddingModelStatus(BaseModel):
    model: str
    dimension: int | None
    label: str | None


class EmbeddingProviderStatus(BaseModel):
    provider: str
    available: bool
    reason: str | None
    models: list[EmbeddingModelStatus]


class EmbeddingProvidersResponse(BaseModel):
    device: str
    cache_enabled: bool
    providers: list[EmbeddingProviderStatus]
