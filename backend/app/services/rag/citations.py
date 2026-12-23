"""Parse the model's JSON answer and validate its citations against the real sources.

* Markers like ``[2]``, ``[1, 3]`` or ``[1][3]`` (or ``【2】``) are parsed from the answer text.
* A marker for a source number that was not supplied is a hallucinated citation: it is
  removed from the displayed answer and reported in ``invalid``.
* An answer that claims to answer but has no valid citation is *ungrounded* and is
  withheld (the raw output stays in the trace for inspection).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# [n] and the 【n】 form some models (e.g. gpt-oss) emit; valid markers are rewritten as [n].
_GROUP = re.compile(r"[\[【]\s*(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\s*[\]】]")
_JSON_OBJ = re.compile(r"\{.*\}", re.S)


@dataclass
class ParsedAnswer:
    answer: str
    insufficient: bool
    format_ok: bool
    error: str | None = None


def parse_answer(raw: str) -> ParsedAnswer:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    candidates = [text] + [m.group(0) for m in _JSON_OBJ.finditer(text)]
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
            insufficient = obj.get("insufficient_context")
            return ParsedAnswer(obj["answer"].strip(), insufficient is True, True)
    # Not the requested format: keep the text, but say so; citations are still validated.
    return ParsedAnswer(text, False, False, "The model did not return the requested JSON format")


@dataclass
class CitationCheck:
    text: str  # answer with invalid markers removed
    valid: list[int] = field(default_factory=list)  # in order of first appearance
    invalid: list[int] = field(default_factory=list)


def validate_citations(answer: str, n_sources: int) -> CitationCheck:
    valid: list[int] = []
    invalid: list[int] = []

    def fix(m: re.Match[str]) -> str:
        nums = [int(x) for x in re.split(r"\s*[,;]\s*", m.group(1).strip())]
        keep = []
        for n in nums:
            if 1 <= n <= n_sources:
                keep.append(n)
                if n not in valid:
                    valid.append(n)
            elif n not in invalid:
                invalid.append(n)
        return "".join(f"[{n}]" for n in keep)

    cleaned = _GROUP.sub(fix, answer)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return CitationCheck(cleaned, valid, invalid)


def strip_citations(text: str) -> str:
    """For conversation history: old [n] markers refer to old sources."""
    out = re.sub(r"[ \t]+([.,;:!?])", r"\1", _GROUP.sub("", text))
    return re.sub(r"[ \t]{2,}", " ", out).strip()


def citation_entries(valid: list[int], sources: list[Any]) -> list[dict[str, Any]]:
    by_n = {s.n: s for s in sources}
    return [
        {
            "n": n,
            "chunk_id": by_n[n].chunk_id,
            "document_id": by_n[n].document_id,
            "filename": by_n[n].filename,
            "pages": by_n[n].pages,
            "page_label": by_n[n].page_label,
        }
        for n in valid
    ]
