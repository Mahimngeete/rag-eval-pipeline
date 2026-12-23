from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChunkingRequest(BaseModel):
    strategy: str = Field(..., examples=["fixed"])
    params: dict[str, Any] | None = Field(
        None, description="Overrides merged over configs/presets.yaml defaults"
    )


class ChunkOut(BaseModel):
    index: int
    id: str | None = None
    text: str
    char_start: int
    char_end: int
    pages: list[int]
    page_start: int | None
    page_end: int | None
    char_count: int
    token_count: int | None


class SemanticDiagnosticsOut(BaseModel):
    sentence_count: int
    distances: list[float]
    threshold: float | None
    breakpoints: list[int]


class ChunkingPreviewResponse(BaseModel):
    document_id: str
    strategy: str
    config_id: str
    params: dict[str, Any]
    stats: dict[str, Any]
    elapsed_ms: float
    truncated: bool
    chunks: list[ChunkOut]
    diagnostics: SemanticDiagnosticsOut | None = None


class StoreChunksResponse(BaseModel):
    document_id: str
    config_id: str
    strategy: str
    chunk_count: int
    created: bool  # False = identical config already stored, reused


class ChunkConfigOut(BaseModel):
    config_id: str
    strategy: str
    params: dict[str, Any]
    chunk_count: int


class StoredChunksResponse(BaseModel):
    document_id: str
    configs: list[ChunkConfigOut]
    config_id: str | None
    total: int
    chunks: list[ChunkOut]


class StrategyInfo(BaseModel):
    name: str
    label: str
    description: str
    defaults: dict[str, Any] | None
    schema_: dict[str, Any] = Field(alias="schema")
    available: bool
    unavailable_reason: str | None = None

    model_config = {"populate_by_name": True}


class StrategiesResponse(BaseModel):
    strategies: list[StrategyInfo]
    tokenizer: str
    default_strategy: str = "fixed"
