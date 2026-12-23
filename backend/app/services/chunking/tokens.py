"""Token counting for display/statistics.

Uses tiktoken ``cl100k_base`` as a model-agnostic reference tokenizer; exact counts
differ per model, which is why the tokenizer name is reported with every count.
If the encoding cannot be loaded (e.g. offline first run) counts are ``None`` -
never estimated.
"""

from __future__ import annotations

from functools import lru_cache

import structlog

log = structlog.get_logger(__name__)
TOKENIZER_NAME = "cl100k_base"


@lru_cache(maxsize=1)
def _encoding():  # noqa: ANN202
    try:
        import tiktoken

        return tiktoken.get_encoding(TOKENIZER_NAME)
    except Exception as exc:
        log.warning("tokenizer_unavailable", tokenizer=TOKENIZER_NAME, error=str(exc))
        return None


def count_tokens(text: str) -> int | None:
    enc = _encoding()
    if enc is None:
        return None
    return len(enc.encode(text, disallowed_special=()))
