"""Lightweight ChromaDB liveness check."""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Any


@lru_cache(maxsize=4)
def _client(path: str):  # noqa: ANN202
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    return chromadb.PersistentClient(path=path, settings=ChromaSettings(anonymized_telemetry=False))


def check_chroma(path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        _client(str(path)).heartbeat()
        return {"status": "ok", "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
    except Exception as exc:
        return {"status": "error", "detail": f"{type(exc).__name__}: {exc}"[:300]}
