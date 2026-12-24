"""Text cleaning. Conservative by design: normalise, never rewrite content.

Pipeline (per page, then across pages)::

    unicode normalisation -> control-char removal -> line-break normalisation
    -> repeated header/footer removal (cross-page) -> whitespace normalisation

What we deliberately do NOT do:
* NFKC normalisation - it would turn x² into x2 and ½ into 1⁄2, destroying math.
* Re-flowing lines or de-hyphenating - too easy to corrupt technical text.
* Removing zero-width (non-)joiners - they are meaningful in many scripts.

Bump ``CLEANING_VERSION`` whenever behaviour changes: it is part of every chunking
config hash, so stale chunks/indexes are never silently reused.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

CLEANING_VERSION = "v1"

_LIGATURES = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
)
# Exotic spaces -> plain space.
_SPACES = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
# Invisible characters that carry no meaning for retrieval (ZWSP, word joiner, BOM, soft hyphen).
_INVISIBLE = re.compile(r"[\u200b\u2060\ufeff\u00ad]")
_INTERNAL_SPACE_RUN = re.compile(r"(?<=\S)[ \t]{2,}")
_TRAILING_WS = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")
_DIGITS = re.compile(r"\d+")


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_LIGATURES)
    text = _SPACES.sub(" ", text)
    return _INVISIBLE.sub("", text)


def remove_control_chars(text: str) -> str:
    """Drop C0/C1 control characters except tab and newline (form feed -> newline)."""
    text = text.replace("\f", "\n").replace("\v", "\n")
    return "".join(ch for ch in text if ch in "\t\n" or unicodedata.category(ch) != "Cc")


def normalize_line_breaks(text: str) -> str:
    return (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n\n")
    )


def normalize_whitespace(text: str) -> str:
    """Collapse internal space runs (keeping leading indentation), trim lines, cap blank lines."""
    text = _INTERNAL_SPACE_RUN.sub(" ", text)
    text = _TRAILING_WS.sub("", text)
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)
    return text.strip("\n").strip()


def basic_clean(text: str) -> str:
    """Everything except header/footer removal (which needs all pages).

    Line breaks are normalised FIRST: ``\\r`` is a control character, and removing it
    before converting it would merge lines.
    """
    return remove_control_chars(normalize_unicode(normalize_line_breaks(text)))


# ---------------------------------------------------------------------------
# Repeated header / footer detection
# ---------------------------------------------------------------------------


@dataclass
class HeaderFooterConfig:
    zone_lines: int = 3  # inspect this many non-empty lines at the top and bottom of each page
    min_pages: int = 3  # need at least this many non-empty pages to detect repetition
    min_fraction: float = 0.6  # a line must recur on >= this fraction of non-empty pages
    max_line_chars: int = 150  # headers/footers are short
    # Digits are wildcards ("Page 3 of 10" == "Page 4 of 10") only for lines this short;
    # longer lines must repeat exactly, so numbered body text is never mistaken for a header.
    max_numbered_words: int = 8


def _key(line: str, cfg: HeaderFooterConfig) -> str:
    exact = " ".join(line.lower().split())
    if len(exact.split()) <= cfg.max_numbered_words:
        return _DIGITS.sub("#", exact)
    return exact


def _zone_keys(lines: list[str], idx: list[int], cfg: HeaderFooterConfig) -> set[str]:
    """Candidate keys in one page zone. A key occurring twice in the same zone is
    templated content (e.g. numbered list items), not a running header/footer."""
    counts = Counter(_key(lines[j], cfg) for j in idx if len(lines[j]) <= cfg.max_line_chars)
    return {k for k, n in counts.items() if n == 1}


def _zones(lines: list[str], n: int) -> tuple[list[int], list[int]]:
    idx = [i for i, ln in enumerate(lines) if ln.strip()]
    return idx[:n], idx[-n:] if idx else []


@dataclass
class HeaderFooterResult:
    pages: list[str]
    removed: list[list[str]] = field(default_factory=list)  # per page, removed lines
    header_keys: set[str] = field(default_factory=set)
    footer_keys: set[str] = field(default_factory=set)


def remove_repeated_headers_footers(
    pages: list[str], config: HeaderFooterConfig | None = None
) -> HeaderFooterResult:
    cfg = config or HeaderFooterConfig()
    split = [p.split("\n") for p in pages]
    non_empty = [i for i, p in enumerate(pages) if p.strip()]
    if len(non_empty) < cfg.min_pages:
        return HeaderFooterResult(pages=list(pages), removed=[[] for _ in pages])

    top_counts: Counter[str] = Counter()
    bottom_counts: Counter[str] = Counter()
    for i in non_empty:
        top, bottom = _zones(split[i], cfg.zone_lines)
        top_counts.update(_zone_keys(split[i], top, cfg))
        bottom_counts.update(_zone_keys(split[i], bottom, cfg))

    needed = max(cfg.min_pages, cfg.min_fraction * len(non_empty))
    header_keys = {k for k, c in top_counts.items() if k and c >= needed}
    footer_keys = {k for k, c in bottom_counts.items() if k and c >= needed}

    out_pages: list[str] = []
    removed: list[list[str]] = []
    for lines in split:
        top, bottom = _zones(lines, cfg.zone_lines)
        top_ok, bottom_ok = _zone_keys(lines, top, cfg), _zone_keys(lines, bottom, cfg)
        drop = {j for j in top if (k := _key(lines[j], cfg)) in header_keys and k in top_ok}
        drop |= {j for j in bottom if (k := _key(lines[j], cfg)) in footer_keys and k in bottom_ok}
        removed.append([lines[j].strip() for j in sorted(drop)])
        out_pages.append("\n".join(ln for j, ln in enumerate(lines) if j not in drop))
    return HeaderFooterResult(
        pages=out_pages, removed=removed, header_keys=header_keys, footer_keys=footer_keys
    )


# ---------------------------------------------------------------------------
# Document-level entry point
# ---------------------------------------------------------------------------


@dataclass
class CleanedPages:
    pages: list[str]
    removed_lines: list[list[str]]


def clean_pages(raw_pages: list[str], *, detect_headers_footers: bool = True) -> CleanedPages:
    pre = [basic_clean(p) for p in raw_pages]
    if detect_headers_footers:
        hf = remove_repeated_headers_footers(pre)
        pre, removed = hf.pages, hf.removed
    else:
        removed = [[] for _ in pre]
    return CleanedPages(pages=[normalize_whitespace(p) for p in pre], removed_lines=removed)
