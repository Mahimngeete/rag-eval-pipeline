from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExtractedPage:
    """One page (PDF) or one whole-document section (DOCX/TXT/MD), 1-based."""

    page_number: int
    text: str
    image_count: int = 0
    error: str | None = None  # extraction failed for this page only


@dataclass
class ExtractedDocument:
    pages: list[ExtractedPage]
    paginated: bool  # True only for formats with real pages (PDF)
    metadata: dict[str, Any] = field(default_factory=dict)
