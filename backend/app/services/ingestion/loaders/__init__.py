from __future__ import annotations

from collections.abc import Callable

from app.services.ingestion.loaders.base import ExtractedDocument, ExtractedPage
from app.services.ingestion.loaders.docx import load_docx
from app.services.ingestion.loaders.pdf import load_pdf
from app.services.ingestion.loaders.text import load_text

LOADERS: dict[str, Callable[[bytes], ExtractedDocument]] = {
    "pdf": load_pdf,
    "docx": load_docx,
    "txt": load_text,
    "md": load_text,
}


def load_document(file_type: str, data: bytes) -> ExtractedDocument:
    try:
        loader = LOADERS[file_type]
    except KeyError as exc:
        raise ValueError(f"No loader for file type {file_type!r}") from exc
    return loader(data)


__all__ = ["ExtractedDocument", "ExtractedPage", "load_document"]
