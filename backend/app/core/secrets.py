"""Secret redaction for any text that may leave the process (logs, API errors, stored errors).

Two layers:
* the exact values of configured secrets, registered at startup (``register``);
* patterns of well-known API key formats, which also catch keys that were never
  registered (an old key pasted somewhere, a key echoed back by an SDK error).

Redaction is applied at the provider boundary (where SDK errors become our errors), in the
logging pipeline, in the API error envelope and wherever an error message is stored.
"""

from __future__ import annotations

import re
import threading
from typing import Any

REDACTED = "***"
MIN_SECRET_LEN = 8  # shorter values would redact ordinary words

# Groq keys (gsk_...), Google API keys (AIza...) and Google "AQ." style tokens.
KEY_PATTERN = re.compile(r"gsk_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_\-]{30,}|AQ\.[0-9A-Za-z_\-.]{20,}")

_lock = threading.Lock()
_secrets: set[str] = set()


def register(*values: str | None) -> None:
    """Remember secret values so they are redacted wherever they appear."""
    with _lock:
        for v in values:
            v = (v or "").strip()
            if len(v) >= MIN_SECRET_LEN:
                _secrets.add(v)


def redact(text: Any) -> Any:
    """Return ``text`` with secrets replaced; non-strings are returned unchanged."""
    if not isinstance(text, str) or not text:
        return text
    with _lock:
        known = sorted(_secrets, key=len, reverse=True)
    for s in known:
        if s in text:
            text = text.replace(s, REDACTED)
    return KEY_PATTERN.sub(REDACTED, text)


def redact_obj(obj: Any, _depth: int = 0) -> Any:
    """Redact strings inside dicts / lists / tuples (bounded depth)."""
    if _depth > 8:
        return obj
    if isinstance(obj, str):
        return redact(obj)
    if isinstance(obj, dict):
        return {k: redact_obj(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(redact_obj(v, _depth + 1) for v in obj)
    return obj
