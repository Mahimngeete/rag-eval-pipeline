"""Document lifecycle: register upload -> process (extract + clean) -> delete.

Storage safety: files are stored as ``<document_id><ext>`` inside the upload
directory. User-supplied filenames are display metadata only and never touch a path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.errors import AppError, ConflictError, NotFoundError, StorageError
from app.core.hashing import sha256_bytes
from app.db.base import new_id, utcnow
from app.db.models import Chunk, Document, DocumentPage, DocumentStatus
from app.services.ingestion.cleaning import CLEANING_VERSION, clean_pages
from app.services.ingestion.loaders import ExtractedDocument, load_document
from app.services.ingestion.validation import validate_upload

log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Upload registration
# ---------------------------------------------------------------------------


@dataclass
class UploadOutcome:
    filename: str
    status: str  # created | duplicate | rejected
    document: Document | None = None
    error_code: str | None = None
    error_message: str | None = None


def resolve_storage_path(settings: Settings, storage_name: str) -> Path:
    """Resolve a stored file name, refusing anything that escapes the upload dir."""
    base = settings.upload_dir.resolve()
    path = (base / storage_name).resolve()
    if path.parent != base:
        raise StorageError("Invalid storage path", code="invalid_path")
    return path


def register_upload(
    session: Session, settings: Settings, filename: str, data: bytes
) -> UploadOutcome:
    try:
        vf = validate_upload(
            filename,
            data,
            max_bytes=settings.max_upload_bytes,
            allowed_extensions=settings.allowed_extensions,
        )
    except AppError as exc:
        return UploadOutcome(filename, "rejected", error_code=exc.code, error_message=exc.message)

    digest = sha256_bytes(data)
    existing = session.scalar(select(Document).where(Document.sha256 == digest))
    if existing is not None:
        return UploadOutcome(
            filename,
            "duplicate",
            document=existing,
            error_code="duplicate_file",
            error_message=f"Identical content already uploaded as '{existing.original_filename}'",
        )

    doc_id = new_id()
    storage_name = f"{doc_id}{vf.extension}"
    path = resolve_storage_path(settings, storage_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    doc = Document(
        id=doc_id,
        filename=vf.safe_filename,
        original_filename=filename[:255],
        file_type=vf.file_type,
        sha256=digest,
        size_bytes=vf.size_bytes,
        status=DocumentStatus.UPLOADED,
        storage_path=storage_name,
        metadata_={},
    )
    session.add(doc)
    try:
        session.commit()
    except IntegrityError:  # concurrent upload of the same content
        session.rollback()
        path.unlink(missing_ok=True)
        existing = session.scalar(select(Document).where(Document.sha256 == digest))
        return UploadOutcome(
            filename,
            "duplicate",
            document=existing,
            error_code="duplicate_file",
            error_message="Identical content already uploaded",
        )
    return UploadOutcome(filename, "created", document=doc)


# ---------------------------------------------------------------------------
# Processing (runs as a background job)
# ---------------------------------------------------------------------------


def _warnings(extracted: ExtractedDocument, clean: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pages = extracted.pages
    image_only = [
        p.page_number
        for p, c in zip(pages, clean, strict=True)
        if not c.strip() and p.image_count > 0 and not p.error
    ]
    errors = [p.page_number for p in pages if p.error]
    blank = [
        p.page_number
        for p, c in zip(pages, clean, strict=True)
        if not c.strip() and p.image_count == 0 and not p.error
    ]

    if image_only:
        noun = "page contains" if len(image_only) == 1 else "pages contain"
        out.append(
            {
                "code": "image_only_pages",
                "severity": "warning",
                "pages": image_only,
                "message": (
                    f"{len(image_only)} {noun} images but no extractable text "
                    "(likely scanned). OCR is not supported, so this content is not "
                    "searchable and cannot be cited."
                ),
            }
        )
    if errors:
        out.append(
            {
                "code": "page_extraction_errors",
                "severity": "warning",
                "pages": errors,
                "message": f"Text extraction failed on {len(errors)} page(s); they are excluded.",
            }
        )
    if blank and extracted.paginated:
        out.append(
            {
                "code": "blank_pages",
                "severity": "info",
                "pages": blank,
                "message": f"{len(blank)} blank page(s) with no text or images.",
            }
        )
    if not extracted.paginated and pages and pages[0].image_count and clean[0].strip():
        out.append(
            {
                "code": "embedded_images",
                "severity": "info",
                "pages": [],
                "message": (
                    f"The document embeds {pages[0].image_count} image(s); "
                    "text inside images is not extracted."
                ),
            }
        )
    return out


def process_document(
    session_factory: sessionmaker[Session], settings: Settings, doc_id: str
) -> dict[str, Any]:
    """Extract, clean and persist pages. Never leaves the document in 'processing'."""
    with session_factory() as s:
        doc = s.get(Document, doc_id)
        if doc is None:
            raise NotFoundError("Document not found")
        doc.status = DocumentStatus.PROCESSING
        doc.error = None
        s.commit()
        try:
            data = resolve_storage_path(settings, doc.storage_path).read_bytes()
            extracted = load_document(doc.file_type, data)
            result = _persist_extraction(s, doc, extracted)
            s.commit()
            log.info(
                "document_processed", document_id=doc_id, status=doc.status, pages=doc.page_count
            )
            return result
        except Exception as exc:
            s.rollback()
            doc = s.get(Document, doc_id)
            assert doc is not None
            doc.status = DocumentStatus.FAILED
            doc.error = (
                exc.message
                if isinstance(exc, AppError)
                else (f"Processing failed: {type(exc).__name__}")
            )
            doc.processed_at = utcnow()
            s.commit()
            log.warning("document_failed", document_id=doc_id, error_type=type(exc).__name__)
            return {
                "document_id": doc_id,
                "status": doc.status,
                "error": doc.error,
                "_status": "failed",
            }


def _persist_extraction(s: Session, doc: Document, extracted: ExtractedDocument) -> dict[str, Any]:
    raw = [p.text for p in extracted.pages]
    cleaned = clean_pages(raw, detect_headers_footers=extracted.paginated)

    # Re-processing replaces pages and invalidates chunks derived from old text.
    s.execute(delete(Chunk).where(Chunk.document_id == doc.id))
    s.execute(delete(DocumentPage).where(DocumentPage.document_id == doc.id))

    for page, clean, removed in zip(
        extracted.pages, cleaned.pages, cleaned.removed_lines, strict=True
    ):
        meta: dict[str, Any] = {}
        if removed:
            meta["removed_lines"] = removed
        if page.error:
            meta["extraction_error"] = page.error
        if not clean.strip() and page.image_count > 0 and not page.error:
            meta["image_only"] = True
        s.add(
            DocumentPage(
                document_id=doc.id,
                page_number=page.page_number,
                raw_text=page.text,
                clean_text=clean,
                char_count=len(clean),
                is_empty=not clean.strip(),
                image_count=page.image_count,
                metadata_=meta,
            )
        )

    warnings = _warnings(extracted, cleaned.pages)
    pages_with_text = sum(1 for c in cleaned.pages if c.strip())
    stats = {
        "pages_total": len(extracted.pages),
        "pages_with_text": pages_with_text,
        "chars_raw": sum(len(r) for r in raw),
        "chars_clean": sum(len(c) for c in cleaned.pages),
        "removed_header_footer_lines": sum(len(r) for r in cleaned.removed_lines),
    }
    doc.page_count = len(extracted.pages) if extracted.paginated else None
    doc.metadata_ = {
        **extracted.metadata,
        "paginated": extracted.paginated,
        "cleaning_version": CLEANING_VERSION,
        "extraction": stats,
        "warnings": warnings,
    }
    doc.processed_at = utcnow()

    if pages_with_text == 0:
        doc.status = DocumentStatus.FAILED
        scanned = any(w["code"] == "image_only_pages" for w in warnings)
        doc.error = (
            "No extractable text: the document appears to be scanned or image-only. "
            "OCR is not supported."
            if scanned
            else "No extractable text found in the document."
        )
    elif any(w["severity"] == "warning" for w in warnings):
        doc.status = DocumentStatus.PROCESSED_WITH_WARNINGS
        doc.error = None
    else:
        doc.status = DocumentStatus.PROCESSED
        doc.error = None
    return {"document_id": doc.id, "status": doc.status, **stats}


# ---------------------------------------------------------------------------
# Management
# ---------------------------------------------------------------------------


def get_document_or_404(s: Session, doc_id: str) -> Document:
    doc = s.get(Document, doc_id)
    if doc is None:
        raise NotFoundError("Document not found", details={"document_id": doc_id})
    return doc


def ensure_not_processing(doc: Document) -> None:
    if doc.status == DocumentStatus.PROCESSING:
        raise ConflictError("The document is currently being processed; try again shortly")


def delete_document(s: Session, settings: Settings, doc_id: str) -> None:
    doc = get_document_or_404(s, doc_id)
    ensure_not_processing(doc)
    storage = doc.storage_path
    s.delete(doc)  # pages via ORM cascade; chunks/index rows via FK ON DELETE CASCADE
    s.commit()
    try:
        resolve_storage_path(settings, storage).unlink(missing_ok=True)
    except OSError as exc:  # the DB is authoritative; report but don't resurrect the row
        log.warning("file_delete_failed", document_id=doc_id, error=str(exc))


def documents_needing_processing(s: Session) -> list[str]:
    """Documents a previous process left unprocessed (crash/restart)."""
    rows = s.scalars(
        select(Document.id).where(
            Document.status.in_([DocumentStatus.UPLOADED, DocumentStatus.PROCESSING])
        )
    )
    return list(rows)
