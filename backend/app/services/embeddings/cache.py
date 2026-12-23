"""Embedding cache + caching provider wrapper.

Key = sha256(embedding config id, kind, text). The config id covers provider, model,
dimension and params, so a cached vector can only ever be served for the exact same
embedding space - the cache can never substitute one model's vectors for another's.
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass

import numpy as np
import structlog
from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import EmbeddingCacheEntry
from app.services.embeddings.base import EmbeddingProvider, EmbeddingSpec

log = structlog.get_logger(__name__)
_SQL_IN_LIMIT = 500


def cache_key(config_id: str, kind: str, text: str) -> str:
    return hashlib.sha256(f"{config_id}\x00{kind}\x00{text}".encode()).hexdigest()


class EmbeddingCache:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._sf = session_factory

    def get_many(
        self, config_id: str, kind: str, keys: list[str], dimension: int
    ) -> dict[str, list[float]]:
        found: dict[str, list[float]] = {}
        with self._sf() as s:
            for i in range(0, len(keys), _SQL_IN_LIMIT):
                rows = s.execute(
                    select(
                        EmbeddingCacheEntry.key,
                        EmbeddingCacheEntry.vector,
                        EmbeddingCacheEntry.dimension,
                    ).where(EmbeddingCacheEntry.key.in_(keys[i : i + _SQL_IN_LIMIT]))
                ).all()
                for key, blob, dim in rows:
                    if dim == dimension:  # defensive; the key already pins the space
                        found[key] = np.frombuffer(blob, dtype=np.float32).astype(float).tolist()
        return found

    def put_many(self, config_id: str, kind: str, items: dict[str, list[float]]) -> None:
        if not items:
            return
        rows = [
            {
                "key": k,
                "embedding_config_id": config_id,
                "kind": kind,
                "dimension": len(v),
                "vector": np.asarray(v, dtype=np.float32).tobytes(),
            }
            for k, v in items.items()
        ]
        with self._sf() as s:
            for i in range(0, len(rows), _SQL_IN_LIMIT):
                stmt = sqlite_insert(EmbeddingCacheEntry).values(rows[i : i + _SQL_IN_LIMIT])
                s.execute(stmt.on_conflict_do_nothing(index_elements=["key"]))
            s.commit()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0  # unique texts actually sent to the provider
    load_ms: float = 0.0  # time spent loading the model (only when something was embedded)


class CachedEmbeddingProvider(EmbeddingProvider):
    """Serves cached vectors; sends only unique, uncached texts to the inner provider."""

    def __init__(self, inner: EmbeddingProvider, cache: EmbeddingCache) -> None:
        self.inner = inner
        self.cache = cache
        self._local = threading.local()

    @property
    def spec(self) -> EmbeddingSpec:
        return self.inner.spec

    def warm(self) -> None:
        self.inner.warm()

    @property
    def last_stats(self) -> CacheStats:
        """Stats of the most recent call on this thread."""
        return getattr(self._local, "stats", CacheStats())

    def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        spec = self.inner.spec
        cid = spec.config_id
        keys = [cache_key(cid, kind, t) for t in texts]
        cached = self.cache.get_many(cid, kind, list(dict.fromkeys(keys)), spec.dimension)

        load_ms = 0.0
        missing: dict[str, str] = {}  # key -> text, unique
        for k, t in zip(keys, texts, strict=True):
            if k not in cached and k not in missing:
                missing[k] = t
        if missing:
            t0 = time.perf_counter()
            self.inner.warm()  # all-cached calls never load the model at all
            load_ms = (time.perf_counter() - t0) * 1000
            texts_to_embed = list(missing.values())
            if kind == "query":
                vectors = [self.inner.embed_query(t) for t in texts_to_embed]
            else:
                vectors = self.inner.embed_documents(texts_to_embed)
            fresh = dict(zip(missing.keys(), vectors, strict=True))
            self.cache.put_many(cid, kind, fresh)
            cached.update(fresh)
        # hits = inputs served without a provider call (cached or duplicated in this batch)
        self._local.stats = CacheStats(
            hits=len(texts) - len(missing), misses=len(missing), load_ms=load_ms
        )
        return [cached[k] for k in keys]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document") if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]
