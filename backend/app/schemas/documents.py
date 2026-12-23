from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.db.models import Document


class DocumentWarning(BaseModel):
    code: str
    severity: Literal["warning", "info"]
    message: str
    pages: list[int] = Field(default_factory=list)


class IndexingSummary(BaseModel):
    """How many vector indexes hold this document, by entry status.

    Only ``indexed`` entries are searchable (Playground, experiments). Processing and chunk
    previews alone do not make a document searchable - indexing is a separate step.
    """

    indexed: int = 0
    in_progress: int = 0
    failed: int = 0


class DocumentOut(BaseModel):
    id: str
    filename: str
    original_filename: str
    file_type: str
    size_bytes: int
    page_count: int | None
    status: str
    error: str | None
    uploaded_at: datetime
    processed_at: datetime | None
    paginated: bool | None
    warnings: list[DocumentWarning]
    metadata: dict[str, Any]
    indexing: IndexingSummary | None = None  # filled by the list / detail endpoints

    @classmethod
    def from_model(cls, d: Document, indexing: IndexingSummary | None = None) -> DocumentOut:
        meta = dict(d.metadata_ or {})
        warnings = meta.pop("warnings", [])
        return cls(
            id=d.id,
            filename=d.filename,
            original_filename=d.original_filename,
            file_type=d.file_type,
            size_bytes=d.size_bytes,
            page_count=d.page_count,
            status=d.status,
            error=d.error,
            uploaded_at=d.uploaded_at,
            processed_at=d.processed_at,
            paginated=meta.get("paginated"),
            warnings=[DocumentWarning.model_validate(w) for w in warnings],
            metadata=meta,
            indexing=indexing,
        )


class ErrorInfo(BaseModel):
    code: str
    message: str


class UploadResult(BaseModel):
    filename: str
    status: Literal["created", "duplicate", "rejected"]
    document: DocumentOut | None = None
    job_id: str | None = None
    error: ErrorInfo | None = None


class UploadResponse(BaseModel):
    results: list[UploadResult]
    created: int
    duplicates: int
    rejected: int


class PageOut(BaseModel):
    page_number: int
    char_count: int
    is_empty: bool
    image_count: int
    image_only: bool
    extraction_error: str | None
    removed_lines: list[str]
    clean_text: str
    raw_text: str | None = None
    # Offsets of this page inside the joined document text that chunk offsets refer to.
    char_start: int | None
    char_end: int | None


class PagesResponse(BaseModel):
    document_id: str
    paginated: bool
    total_chars: int
    pages: list[PageOut]


class ProcessResponse(BaseModel):
    document: DocumentOut
    job_id: str
