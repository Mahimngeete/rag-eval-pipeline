from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RerankOverrides(BaseModel):
    enabled: bool | None = None
    provider: str | None = None
    model: str | None = None
    candidate_count: int | None = None


class RetrievalOverrides(BaseModel):
    """Any field left out uses configs/presets.yaml."""

    method: str | None = Field(None, examples=["hybrid"])
    top_k: int | None = None
    candidate_k: int | None = None
    similarity_threshold: float | None = None
    rrf_k: int | None = None
    dense_weight: float | None = None
    bm25_weight: float | None = None
    document_ids: list[str] | None = Field(None, max_length=1000)
    rerank: RerankOverrides | None = None

    def overrides(self) -> dict[str, Any]:
        """The fields to change. An explicit null is kept only where it means something:
        no similarity threshold, or all documents."""
        nulls = {
            k: None
            for k in ("similarity_threshold", "document_ids")
            if k in self.model_fields_set and getattr(self, k) is None
        }
        return self.model_dump(exclude_none=True) | nulls


class GenerationOverrides(BaseModel):
    provider: str | None = Field(None, examples=["groq"])
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    max_context_chars: int | None = None
    query_rewrite: str | None = None
    history_turns: int | None = None


class SearchRequest(BaseModel):
    index_id: str
    query: str = Field(..., max_length=4000)
    retrieval: RetrievalOverrides = Field(default_factory=RetrievalOverrides)


class AnswerRequest(BaseModel):
    index_id: str
    question: str = Field(..., max_length=4000)
    retrieval: RetrievalOverrides = Field(default_factory=RetrievalOverrides)
    generation: GenerationOverrides = Field(default_factory=GenerationOverrides)


class ChatCreate(BaseModel):
    title: str | None = Field(None, max_length=255)
    index_id: str | None = None


class ChatMessageRequest(AnswerRequest):
    pass


class ChatMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    content: str
    rewritten_query: str | None
    status: str | None
    model: str | None
    latency: dict[str, Any]
    retrieved_chunks: list[dict[str, Any]]
    trace: dict[str, Any]
    created_at: datetime


class ChatSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str | None
    index_id: str | None
    created_at: datetime
    message_count: int = 0


class ChatSessionDetail(ChatSessionOut):
    messages: list[ChatMessageOut]


class ChatTurnResponse(BaseModel):
    user: ChatMessageOut
    assistant: ChatMessageOut


class ProviderStatus(BaseModel):
    provider: str
    available: bool
    reason: str | None
    models: list[dict[str, Any]]


class RagOptions(BaseModel):
    defaults: dict[str, Any]
    llm: list[ProviderStatus]
    rerankers: list[ProviderStatus]
    default_llm: str | None
    default_reranker: str | None
