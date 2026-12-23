from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_job_runner, get_vector_store
from app.core.config import Settings, get_settings
from app.core.errors import ValidationFailedError
from app.db.models import Document, DocumentPage, DocumentStatus, IndexDocument, IndexStatus
from app.db.session import get_session, get_sessionmaker
from app.schemas.documents import (
    DocumentOut,
    ErrorInfo,
    IndexingSummary,
    PageOut,
    PagesResponse,
    ProcessResponse,
    UploadResponse,
    UploadResult,
)
from app.services.chunking.source import build_source_text
from app.services.indexing.service import purge_document_vectors
from app.services.ingestion import service as docs
from app.services.jobs.runner import JobRunner
from app.services.vectorstore.chroma import VectorStore

router = APIRouter(prefix="/documents", tags=["documents"])

_MEDIA_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
}


def submit_processing(runner: JobRunner, settings: Settings, doc_id: str) -> str:
    sf = get_sessionmaker()
    return runner.submit(
        "process_document",
        {"document_id": doc_id},
        lambda _ctx: docs.process_document(sf, settings, doc_id),
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_documents(
    files: list[UploadFile] = File(..., description="One or more PDF/DOCX/TXT/MD files"),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    runner: JobRunner = Depends(get_job_runner),
) -> UploadResponse:
    """Upload files. Each file gets its own outcome: created, duplicate or rejected (+ reason).

    Accepted files are processed in the background; poll the document (or job) status.
    """
    if len(files) > settings.max_files_per_upload:
        raise ValidationFailedError(
            f"At most {settings.max_files_per_upload} files per upload", code="too_many_files"
        )
    results: list[UploadResult] = []
    for f in files:
        # Read at most limit+1 bytes: enough to detect "too large" without unbounded memory.
        data = await f.read(settings.max_upload_bytes + 1)
        await f.close()
        outcome = docs.register_upload(session, settings, f.filename or "", data)
        job_id = None
        if outcome.status == "created" and outcome.document is not None:
            job_id = submit_processing(runner, settings, outcome.document.id)
            session.expire(outcome.document)  # job updated it in another session
        results.append(
            UploadResult(
                filename=outcome.filename,
                status=outcome.status,
                document=DocumentOut.from_model(outcome.document) if outcome.document else None,
                job_id=job_id,
                error=ErrorInfo(code=outcome.error_code, message=outcome.error_message)
                if outcome.error_code
                else None,
            )
        )
    count = lambda s: sum(1 for r in results if r.status == s)  # noqa: E731
    return UploadResponse(
        results=results,
        created=count("created"),
        duplicates=count("duplicate"),
        rejected=count("rejected"),
    )


def indexing_summaries(session: Session, doc_ids: list[str]) -> dict[str, IndexingSummary]:
    """Per document: number of index entries that are indexed / in progress / failed."""
    out = {d: IndexingSummary() for d in doc_ids}
    if not doc_ids:
        return out
    rows = session.execute(
        select(IndexDocument.document_id, IndexDocument.status, func.count())
        .where(IndexDocument.document_id.in_(doc_ids))
        .group_by(IndexDocument.document_id, IndexDocument.status)
    )
    for doc_id, status, n in rows:
        s = out[doc_id]
        if status == IndexStatus.INDEXED:
            s.indexed += n
        elif status in IndexStatus.ACTIVE:
            s.in_progress += n
        elif status == IndexStatus.FAILED:
            s.failed += n
    return out


@router.get("", response_model=list[DocumentOut])
def list_documents(
    status: str | None = Query(None, description="Filter by status"),
    session: Session = Depends(get_session),
) -> list[DocumentOut]:
    stmt = select(Document).order_by(Document.uploaded_at.desc())
    if status:
        stmt = stmt.where(Document.status == status)
    documents = list(session.scalars(stmt))
    summaries = indexing_summaries(session, [d.id for d in documents])
    return [DocumentOut.from_model(d, summaries[d.id]) for d in documents]


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, session: Session = Depends(get_session)) -> DocumentOut:
    doc = docs.get_document_or_404(session, document_id)
    return DocumentOut.from_model(doc, indexing_summaries(session, [doc.id])[doc.id])


@router.get("/{document_id}/pages", response_model=PagesResponse)
def get_pages(
    document_id: str,
    include_raw: bool = Query(False, description="Also return the uncleaned extracted text"),
    session: Session = Depends(get_session),
) -> PagesResponse:
    doc = docs.get_document_or_404(session, document_id)
    pages = list(
        session.scalars(
            select(DocumentPage)
            .where(DocumentPage.document_id == doc.id)
            .order_by(DocumentPage.page_number)
        )
    )
    paginated = bool((doc.metadata_ or {}).get("paginated", doc.file_type == "pdf"))
    source = build_source_text([(p.page_number, p.clean_text) for p in pages], paginated=paginated)
    out = []
    for p in pages:
        span = source.span_of(p.page_number)
        meta = p.metadata_ or {}
        out.append(
            PageOut(
                page_number=p.page_number,
                char_count=p.char_count,
                is_empty=p.is_empty,
                image_count=p.image_count,
                image_only=bool(meta.get("image_only")),
                extraction_error=meta.get("extraction_error"),
                removed_lines=meta.get("removed_lines", []),
                clean_text=p.clean_text,
                raw_text=p.raw_text if include_raw else None,
                char_start=span.start if span else None,
                char_end=span.end if span else None,
            )
        )
    return PagesResponse(
        document_id=doc.id, paginated=paginated, total_chars=len(source.text), pages=out
    )


@router.get("/{document_id}/file", response_class=FileResponse)
def download_original(
    document_id: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    """The original uploaded file (inline, for previewing in the browser)."""
    doc = docs.get_document_or_404(session, document_id)
    path = docs.resolve_storage_path(settings, doc.storage_path)
    if not path.exists():
        raise ValidationFailedError("The stored file is missing", code="file_missing")
    return FileResponse(
        path,
        media_type=_MEDIA_TYPES.get(doc.file_type, "application/octet-stream"),
        filename=doc.filename,
        content_disposition_type="inline",
    )


@router.post("/{document_id}/process", response_model=ProcessResponse, status_code=202)
def reprocess_document(
    document_id: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    runner: JobRunner = Depends(get_job_runner),
    store: VectorStore = Depends(get_vector_store),
) -> ProcessResponse:
    """Re-run extraction and cleaning. Existing chunks and vectors for the document are
    discarded (the text may change, so stale vectors must not stay searchable)."""
    doc = docs.get_document_or_404(session, document_id)
    docs.ensure_not_processing(doc)
    purge_document_vectors(session, store, doc.id)
    doc.status = DocumentStatus.UPLOADED
    session.commit()
    job_id = submit_processing(runner, settings, doc.id)
    session.expire(doc)
    return ProcessResponse(document=DocumentOut.from_model(doc), job_id=job_id)


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    store: VectorStore = Depends(get_vector_store),
) -> None:
    """Delete the document, its file, pages, chunks and vectors in every index."""
    doc = docs.get_document_or_404(session, document_id)
    docs.ensure_not_processing(doc)
    purge_document_vectors(session, store, doc.id)
    docs.delete_document(session, settings, document_id)
