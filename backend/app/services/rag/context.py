"""Context construction: numbered, delimited sources with page labels.

Retrieved text is untrusted. It is placed only inside ``<source>`` blocks in the *user*
message (never in the system prompt), and any text that could close or open a
delimiter (``</source>``, ``<sources>``, ``</question>`` ...) is neutralised so a document
cannot break out of its block. Instruction-like text is flagged (not removed - it is
still document content) so the UI and evaluation can show it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.services.retrieval.service import Candidate

_DELIMITER = re.compile(r"<\s*(/?)\s*(sources?|question)\b", re.IGNORECASE)

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|"
            r"system|any)\b.{0,20}\b(instructions?|prompts?|rules?|directions?)",
            re.I | re.S,
        ),
    ),
    (
        "role_change",
        re.compile(r"\byou are now\b|\bact as\b|\bnew (role|persona|instructions?)\b", re.I),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|show|repeat)\b.{0,30}\b(system prompt|"
            r"instructions|hidden prompt)",
            re.I | re.S,
        ),
    ),
    ("fake_role_tag", re.compile(r"^\s*(system|assistant)\s*:", re.I | re.M)),
    ("delimiter_escape", re.compile(r"<\s*/?\s*(sources?|question|system)\b", re.I)),
]


def neutralise(text: str) -> str:
    """Make delimiter-like tags inert (``<`` -> ``‹``) without otherwise changing text."""
    return _DELIMITER.sub(lambda m: "‹" + m.group(1) + m.group(2), text)


def detect_injection(text: str) -> list[str]:
    return [name for name, pat in INJECTION_PATTERNS if pat.search(text)]


def page_label(pages: list[int], paginated: bool) -> str | None:
    if not paginated or not pages:
        return None
    pages = sorted(set(pages))
    if len(pages) == 1:
        return f"p. {pages[0]}"
    if pages == list(range(pages[0], pages[-1] + 1)):
        return f"pp. {pages[0]}–{pages[-1]}"
    return "pp. " + ", ".join(map(str, pages))


@dataclass
class Source:
    n: int
    chunk_id: str
    document_id: str
    filename: str
    pages: list[int]
    page_label: str | None
    text: str
    suspicious: list[str] = field(default_factory=list)

    def as_dict(self, include_text: bool = True) -> dict[str, Any]:
        d = {
            "n": self.n,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "pages": self.pages,
            "page_label": self.page_label,
            "chars": len(self.text),
            "suspicious": self.suspicious,
        }
        if include_text:
            d["text"] = self.text
        return d


@dataclass
class BuiltContext:
    sources: list[Source]
    block: str
    dropped: list[str]  # chunk ids left out for the character budget
    chars: int
    max_chars: int


def build_context(
    results: list[Candidate], paginated: dict[str, bool], *, max_chars: int
) -> BuiltContext:
    """Sources in final-rank order. A chunk that would exceed the character budget is
    skipped (and reported); later, smaller chunks may still fit.

    The top-ranked chunk is always included (truncation would misrepresent it, so a
    single over-budget chunk is kept whole and the budget overrun is reported).
    """
    sources: list[Source] = []
    dropped: list[str] = []
    used = 0
    for c in results:
        if sources and used + len(c.text) > max_chars:
            dropped.append(c.chunk_id)
            continue
        used += len(c.text)
        n = len(sources) + 1
        sources.append(
            Source(
                n=n,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                pages=list(c.pages) if paginated.get(c.document_id, True) else [],
                page_label=page_label(c.pages, paginated.get(c.document_id, True)),
                text=c.text,
                suspicious=detect_injection(c.text),
            )
        )
    blocks = []
    for s in sources:
        name = neutralise(s.filename).replace('"', "'")
        pages = f' pages="{s.page_label}"' if s.page_label else ""
        blocks.append(
            f'<source id="{s.n}" document="{name}"{pages}>\n{neutralise(s.text)}\n</source>'
        )
    return BuiltContext(sources, "\n".join(blocks), dropped, used, max_chars)
