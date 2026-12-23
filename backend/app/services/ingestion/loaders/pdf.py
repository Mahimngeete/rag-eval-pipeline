"""PDF loader (PyMuPDF): page-by-page text, preserving page numbers.

A failure on one page is recorded on that page and does not abort the document.
Image counts are kept so image-only (scanned) pages can be detected downstream.
"""

from __future__ import annotations

import pymupdf

from app.core.errors import ValidationFailedError
from app.services.ingestion.loaders.base import ExtractedDocument, ExtractedPage

_META_KEYS = ("title", "author", "subject", "keywords", "creator", "producer", "creationDate")


def load_pdf(data: bytes) -> ExtractedDocument:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValidationFailedError(
            "The PDF is corrupted and cannot be opened", code="corrupted_file"
        ) from exc

    try:
        if doc.needs_pass:
            raise ValidationFailedError("The PDF is password-protected", code="encrypted_file")
        pages: list[ExtractedPage] = []
        for index in range(doc.page_count):
            number = index + 1
            try:
                page = doc.load_page(index)
                text = page.get_text("text", sort=True)  # reading order
                images = len(page.get_images(full=False))
                pages.append(ExtractedPage(page_number=number, text=text, image_count=images))
            except Exception as exc:
                pages.append(
                    ExtractedPage(page_number=number, text="", error=f"{type(exc).__name__}: {exc}")
                )
        raw_meta = doc.metadata or {}
        metadata = {k: raw_meta.get(k) for k in _META_KEYS if raw_meta.get(k)}
        metadata["pdf_format"] = raw_meta.get("format")
        return ExtractedDocument(pages=pages, paginated=True, metadata=metadata)
    finally:
        doc.close()
