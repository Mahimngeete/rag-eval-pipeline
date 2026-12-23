"""Ground-truth relevance of retrieved chunks.

Two kinds of ground truth, in order of precedence:

1. **Chunk-level** ``relevant_chunks = {chunk_id: grade}``. Chunk ids are content hashes of a
   specific chunking configuration, so they only apply when those chunks exist in the
   evaluated index. They are never "translated" to another chunking.
2. **Page-level** ``relevant = [{"document_id", "pages", "grade", "page_grades"}]``. This is
   independent of chunking, which is what makes chunking strategies comparable: a chunk is
   relevant if it overlaps a relevant page of the same document, and its grade is the highest
   grade among the relevant pages it covers. ``pages == []`` marks the whole document.

R (the number of relevant items, used by Recall/MAP/NDCG) is computed over *all* chunks of
the evaluated corpus scope, not only the retrieved ones, so recall is a real recall.

"Evidence recall" measures coverage of the ground-truth evidence units (pages or whole
documents) instead of chunks: two strategies that chunk the same page differently are judged
on whether they surfaced that page, not on how many pieces it was cut into.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

DEFAULT_GRADE = 1
MAX_GRADE = 3


@dataclass(frozen=True)
class ScopeChunk:
    """A chunk of the evaluated corpus (only what relevance needs)."""

    chunk_id: str
    document_id: str
    pages: tuple[int, ...]


@dataclass
class GroundTruth:
    mode: str | None  # "chunk" | "page" | None (no usable ground truth)
    reason: str | None = None  # why mode is None, or a warning
    chunk_grades: dict[str, int] = field(default_factory=dict)
    page_entries: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def grade(self, chunk_id: str, document_id: str, pages: Iterable[int]) -> int:
        if self.mode == "chunk":
            return self.chunk_grades.get(chunk_id, 0)
        if self.mode != "page":
            return 0
        best = 0
        pages = set(pages)
        for e in self.page_entries:
            if e["document_id"] != document_id:
                continue
            if not e["pages"]:
                best = max(best, e["grade"])
                continue
            for p in pages & set(e["pages"]):
                best = max(best, e["page_grades"].get(p, e["grade"]))
        return best

    def evidence_units(self) -> set[tuple[str, int | None]]:
        if self.mode == "chunk":
            return {(cid, None) for cid, g in self.chunk_grades.items() if g > 0}
        units: set[tuple[str, int | None]] = set()
        for e in self.page_entries:
            if e["pages"]:
                units |= {(e["document_id"], p) for p in e["pages"]}
            else:
                units.add((e["document_id"], None))
        return units

    def covered_units(self, retrieved: Sequence[ScopeChunk]) -> set[tuple[str, int | None]]:
        units = self.evidence_units()
        covered: set[tuple[str, int | None]] = set()
        for c in retrieved:
            if self.mode == "chunk":
                if (c.chunk_id, None) in units:
                    covered.add((c.chunk_id, None))
                continue
            if (c.document_id, None) in units:
                covered.add((c.document_id, None))
            covered |= {(c.document_id, p) for p in c.pages if (c.document_id, p) in units}
        return covered


def normalise_relevant(relevant: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canonical page-level entries (ints, sorted, page grades keyed by int)."""
    out = []
    for e in relevant:
        page_grades = {int(k): int(v) for k, v in (e.get("page_grades") or {}).items()}
        out.append(
            {
                "document_id": str(e["document_id"]),
                "pages": sorted({int(p) for p in e.get("pages") or []}),
                "grade": int(e.get("grade") or DEFAULT_GRADE),
                "page_grades": page_grades,
            }
        )
    return out


def resolve_ground_truth(question: dict[str, Any], scope: Sequence[ScopeChunk]) -> GroundTruth:
    """Pick the ground truth that applies to this corpus scope, or explain why none does."""
    chunk_gt = {k: int(v) for k, v in (question.get("relevant_chunks") or {}).items() if int(v) > 0}
    entries = normalise_relevant(question.get("relevant") or [])
    scope_ids = {c.chunk_id for c in scope}
    scope_docs = {c.document_id for c in scope}
    warnings: list[str] = []

    if chunk_gt:
        present = {cid: g for cid, g in chunk_gt.items() if cid in scope_ids}
        if present:
            if len(present) < len(chunk_gt):
                warnings.append(
                    f"{len(chunk_gt) - len(present)} of {len(chunk_gt)} relevant chunk ids are "
                    "not in this index; they are ignored"
                )
            return GroundTruth("chunk", chunk_grades=present, warnings=warnings)
        if not entries:
            return GroundTruth(
                None,
                reason="relevant chunk ids are not in this index (different chunking) and no "
                "page-level ground truth is given",
            )
        warnings.append(
            "the relevant chunk ids belong to a different chunking configuration than this "
            "index; page-level ground truth is used instead"
        )

    if not entries:
        return GroundTruth(None, reason="no relevant documents/pages are labelled")
    in_scope = [e for e in entries if e["document_id"] in scope_docs]
    if len(in_scope) < len(entries):
        warnings.append(
            f"{len(entries) - len(in_scope)} labelled document(s) are not in the evaluated "
            "index scope and cannot be retrieved"
        )
    if not in_scope:
        return GroundTruth(
            None,
            reason="none of the labelled documents are in the evaluated index scope",
            warnings=warnings,
        )
    gt = GroundTruth("page", page_entries=in_scope, warnings=warnings)
    if not any(gt.grade(c.chunk_id, c.document_id, c.pages) for c in scope):
        return GroundTruth(
            None,
            reason="no chunk in the index covers the labelled pages",
            warnings=gt.warnings,
        )
    return gt


def ideal_grades(gt: GroundTruth, scope: Sequence[ScopeChunk]) -> list[int]:
    """Grades of every relevant chunk in scope (defines R and the ideal ranking)."""
    grades = [gt.grade(c.chunk_id, c.document_id, c.pages) for c in scope]
    return [g for g in grades if g > 0]
