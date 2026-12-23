from __future__ import annotations

from fastapi import Request

from app.core.model_registry import ModelRegistry
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.generation.base import LLMProvider
from app.services.jobs.runner import JobRunner
from app.services.retrieval.rerank import Reranker
from app.services.vectorstore.chroma import VectorStore


def get_job_runner(request: Request) -> JobRunner:
    return request.app.state.job_runner


def get_embedding_registry(request: Request) -> EmbeddingRegistry:
    return request.app.state.embedding_registry


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_llm_registry(request: Request) -> ModelRegistry[LLMProvider]:
    return request.app.state.llm_registry


def get_reranker_registry(request: Request) -> ModelRegistry[Reranker]:
    return request.app.state.reranker_registry
