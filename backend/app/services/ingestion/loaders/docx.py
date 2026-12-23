"""DOCX loader (python-docx): paragraphs and tables in document order.

DOCX has no stable page numbers (pagination depends on the renderer), so the whole
document is one section with ``paginated=False``. Tables are flattened row-wise
with " | " between cells so their content stays retrievable.
"""

from __future__ import annotations

import io

from docx import Document as load_docx_document
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.errors import ValidationFailedError
from app.services.ingestion.loaders.base import ExtractedDocument, ExtractedPage


def _iter_blocks(doc):  # noqa: ANN001, ANN202
    body = doc.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, doc)
        elif tag == "tbl":
            yield Table(child, doc)


def _table_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            t = cell.text.strip()
            if not cells or cells[-1] != t:  # merged cells repeat their text
                cells.append(t)
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def load_docx(data: bytes) -> ExtractedDocument:
    try:
        doc = load_docx_document(io.BytesIO(data))
    except Exception as exc:
        raise ValidationFailedError(
            "The Word document is corrupted and cannot be opened", code="corrupted_file"
        ) from exc

    parts: list[str] = []
    n_tables = 0
    for block in _iter_blocks(doc):
        if isinstance(block, Paragraph):
            parts.append(block.text)
        else:
            n_tables += 1
            parts.append(_table_text(block))
    text = "\n".join(parts)

    props = doc.core_properties
    metadata = {
        k: v
        for k, v in {
            "title": props.title,
            "author": props.author,
            "subject": props.subject,
            "created": props.created.isoformat() if props.created else None,
            "modified": props.modified.isoformat() if props.modified else None,
            "paragraphs": len(doc.paragraphs),
            "tables": n_tables,
        }.items()
        if v
    }
    image_count = sum(1 for r in doc.part.rels.values() if "image" in r.reltype)
    return ExtractedDocument(
        pages=[ExtractedPage(page_number=1, text=text, image_count=image_count)],
        paginated=False,
        metadata=metadata,
    )
