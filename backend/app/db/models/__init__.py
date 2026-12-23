"""Import every model here so Alembic autogenerate and metadata see them."""

from app.db.models.chat import ChatMessage, ChatSession
from app.db.models.documents import Document, DocumentPage, DocumentStatus
from app.db.models.evaluation import (
    Dataset,
    DatasetQuestion,
    EvaluationResult,
    EvaluationRun,
    Experiment,
)
from app.db.models.indexing import (
    Chunk,
    ChunkingConfig,
    EmbeddingCacheEntry,
    EmbeddingConfig,
    IndexDocument,
    IndexStatus,
    VectorIndex,
)
from app.db.models.jobs import Job, JobStatus
from app.db.models.settings import ProviderActivity, SettingOverride

__all__ = [
    "ChatMessage",
    "ChatSession",
    "Chunk",
    "ChunkingConfig",
    "Dataset",
    "DatasetQuestion",
    "Document",
    "DocumentPage",
    "DocumentStatus",
    "EmbeddingCacheEntry",
    "EmbeddingConfig",
    "IndexStatus",
    "EvaluationResult",
    "EvaluationRun",
    "Experiment",
    "IndexDocument",
    "Job",
    "JobStatus",
    "ProviderActivity",
    "SettingOverride",
    "VectorIndex",
]
