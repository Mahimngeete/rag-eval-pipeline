"""Offset-preserving sentence segmentation (rule-based, dependency-free).

Boundaries: blank lines (paragraphs), list-item line starts, and sentence-final
punctuation followed by whitespace and a plausible sentence start - except after
common abbreviations and single-letter initials. Imperfect by nature; it only
needs to produce reasonable *units* for semantic boundary detection.
"""

from __future__ import annotations

import re

_ABBREVIATIONS = {
    "e.g",
    "i.e",
    "etc",
    "vs",
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "fig",
    "figs",
    "eq",
    "eqs",
    "no",
    "vol",
    "pp",
    "approx",
    "inc",
    "ltd",
    "co",
    "corp",
    "al",
    "dept",
    "est",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
    "u.s",
    "u.k",
    "ph.d",
    "cf",
    "resp",
    "sec",
    "ch",
}
_PARAGRAPH = re.compile(r"\n[ \t]*\n")
_LIST_ITEM = re.compile(r"\n(?=[ \t]*(?:[-*•▪◦]|\d{1,3}[.)])\s)")
_SENT_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s+[\"'“‘(\[]?[A-Z0-9À-ÖØ-Þ])")


def _word_before(text: str, end: int) -> str:
    """The run of word characters and dots ending at ``end`` (or just before a newline there).

    Scans backwards from ``end``, so the cost is the word's length, not the text's.
    """
    if end and text[end - 1] == "\n":
        end -= 1
    start = end
    while start and (text[start - 1].isalnum() or text[start - 1] in "_."):
        start -= 1
    return text[start:end]


def _split_points(text: str) -> list[int]:
    points: set[int] = set()
    for m in _PARAGRAPH.finditer(text):
        points.add(m.end())
    for m in _LIST_ITEM.finditer(text):
        points.add(m.end())
    for m in _SENT_END.finditer(text):
        token = _word_before(text, m.start()).lower().rstrip(".")
        if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
            continue
        points.add(m.end())
    return sorted(points)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return ``[start, end)`` spans of sentences, whitespace-trimmed, covering all text."""
    spans: list[tuple[int, int]] = []
    bounds = [0, *_split_points(text), len(text)]
    for a, b in zip(bounds, bounds[1:], strict=False):
        seg = text[a:b]
        stripped = seg.strip()
        if not stripped:
            continue
        lead = len(seg) - len(seg.lstrip())
        start = a + lead
        spans.append((start, start + len(stripped)))
    return spans
