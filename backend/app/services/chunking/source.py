"""Page-aware source text: the foundation of correct citations.

Pages are concatenated into one string (so chunks can span page boundaries) while
recording each page's ``[start, end)`` character span. Every chunk carries exact
character offsets into this string; its pages are derived from span overlap, never
guessed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

# A single newline, deliberately NOT a paragraph break: text (and sentences) flow across
# page boundaries in real documents. If pages were joined with "\n\n" - the recursive
# splitter's top-level separator - chunks could never span pages when pages are large.
PAGE_SEPARATOR = "\n"


@dataclass(frozen=True)
class PageSpan:
    page_number: int
    start: int
    end: int  # exclusive


@dataclass(frozen=True)
class SourceText:
    text: str
    spans: tuple[PageSpan, ...]
    paginated: bool = True

    def pages_for(self, start: int, end: int) -> list[int]:
        """Page numbers whose text overlaps ``[start, end)``."""
        return [s.page_number for s in self.spans if s.start < end and start < s.end]

    def span_of(self, page_number: int) -> PageSpan | None:
        return next((s for s in self.spans if s.page_number == page_number), None)


def build_source_text(pages: Iterable[tuple[int, str]], *, paginated: bool = True) -> SourceText:
    """Join ``(page_number, clean_text)`` pairs. Empty pages get no span (nothing to cite)."""
    parts: list[str] = []
    spans: list[PageSpan] = []
    pos = 0
    for number, text in pages:
        if not text or not text.strip():
            continue
        if parts:
            parts.append(PAGE_SEPARATOR)
            pos += len(PAGE_SEPARATOR)
        parts.append(text)
        spans.append(PageSpan(number, pos, pos + len(text)))
        pos += len(text)
    return SourceText(text="".join(parts), spans=tuple(spans), paginated=paginated)


@dataclass
class ChunkDraft:
    """A chunk before persistence. ``text == source.text[char_start:char_end]`` always."""

    index: int
    text: str
    char_start: int
    char_end: int
    pages: list[int]
    token_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def page_start(self) -> int | None:
        return min(self.pages) if self.pages else None

    @property
    def page_end(self) -> int | None:
        return max(self.pages) if self.pages else None


def make_drafts(source: SourceText, offsets: list[tuple[int, int]]) -> list[ChunkDraft]:
    """Build drafts from ``[start, end)`` offsets, verifying page coverage."""
    drafts = []
    for i, (start, end) in enumerate(offsets):
        pages = source.pages_for(start, end)
        if not pages:
            raise AssertionError(f"chunk {i} [{start},{end}) maps to no page")
        drafts.append(ChunkDraft(i, source.text[start:end], start, end, pages))
    return drafts
