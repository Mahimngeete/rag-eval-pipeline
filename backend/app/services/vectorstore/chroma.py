"""ChromaDB vector store.

* One collection per vector index (chunking config x embedding config x distance).
* Collections are created with ``embedding_function=None``: Chroma never embeds text
  itself (its default function would silently use a different model). We always
  supply vectors.
* Every write is dimension-checked against the dimension recorded in the collection's
  metadata at creation time *before* anything is sent to Chroma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import structlog
from chromadb.errors import NotFoundError as CollectionNotFoundError

from app.core.errors import StorageError
from app.services.embeddings.base import EmbeddingDimensionError
from app.services.vectorstore.chroma_health import _client

log = structlog.get_logger(__name__)
DISTANCES = ("cosine", "l2", "ip")


@dataclass(frozen=True)
class CollectionSpec:
    name: str
    dimension: int
    distance: str
    metadata: dict[str, Any]


@dataclass
class VectorHit:
    id: str
    text: str
    distance: float
    metadata: dict[str, Any]


class VectorStore:
    def __init__(self, path: str) -> None:
        self._path = path

    @property
    def client(self):  # noqa: ANN201
        return _client(self._path)

    def _wrap(self, op: str, fn):  # noqa: ANN001, ANN202
        try:
            return fn()
        except (EmbeddingDimensionError, StorageError):
            raise
        except Exception as exc:
            raise StorageError(
                f"Vector store {op} failed: {exc}",
                code="vector_store_error",
                details={"operation": op},
            ) from exc

    def ensure_collection(self, spec: CollectionSpec):  # noqa: ANN201
        if spec.distance not in DISTANCES:
            raise StorageError(f"Unsupported distance metric '{spec.distance}'")

        def create():  # noqa: ANN202
            col = self.client.get_or_create_collection(
                name=spec.name,
                embedding_function=None,
                configuration={"hnsw": {"space": spec.distance}},
                metadata={**spec.metadata, "dimension": spec.dimension, "distance": spec.distance},
            )
            stored = (col.metadata or {}).get("dimension")
            if stored is not None and int(stored) != spec.dimension:
                raise EmbeddingDimensionError(
                    f"Collection '{spec.name}' holds {stored}-d vectors; refusing "
                    f"{spec.dimension}-d writes",
                )
            return col

        return self._wrap("create", create)

    def upsert(
        self,
        spec: CollectionSpec,
        ids: list[str],
        vectors: list[list[float]],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(vectors) == len(texts) == len(metadatas)):
            raise StorageError("upsert arguments have different lengths")
        bad = [i for i, v in enumerate(vectors) if len(v) != spec.dimension]
        if bad:
            raise EmbeddingDimensionError(
                f"{len(bad)} vector(s) do not have the collection dimension {spec.dimension}",
                details={"first_bad_index": bad[0], "got": len(vectors[bad[0]])},
            )
        if not ids:
            return
        col = self.ensure_collection(spec)

        def write() -> None:
            step = max(1, min(len(ids), self.client.get_max_batch_size()))
            for i in range(0, len(ids), step):
                col.upsert(
                    ids=ids[i : i + step],
                    embeddings=vectors[i : i + step],
                    documents=texts[i : i + step],
                    metadatas=metadatas[i : i + step],
                )

        self._wrap("upsert", write)

    def delete_document(self, collection: str, document_id: str) -> None:
        def delete() -> None:
            try:
                col = self.client.get_collection(collection, embedding_function=None)
            except CollectionNotFoundError:
                return  # collection never created: nothing to delete
            col.delete(where={"document_id": document_id})

        self._wrap("delete", delete)

    def count(self, collection: str, document_id: str | None = None) -> int:
        def count() -> int:
            try:
                col = self.client.get_collection(collection, embedding_function=None)
            except CollectionNotFoundError:
                return 0
            if document_id is None:
                return col.count()
            return len(col.get(where={"document_id": document_id}, include=[])["ids"])

        return self._wrap("count", count)

    def query(
        self, spec: CollectionSpec, vector: list[float], k: int, where: dict[str, Any] | None = None
    ) -> list[VectorHit]:
        if len(vector) != spec.dimension:
            raise EmbeddingDimensionError(
                f"Query vector has {len(vector)} dimensions; index expects {spec.dimension}"
            )

        def query() -> list[VectorHit]:
            col = self.client.get_collection(spec.name, embedding_function=None)
            res = col.query(
                query_embeddings=[vector],
                n_results=k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
            return [
                VectorHit(id=i, text=t, distance=float(d), metadata=dict(m or {}))
                for i, t, d, m in zip(
                    res["ids"][0],
                    res["documents"][0],
                    res["distances"][0],
                    res["metadatas"][0],
                    strict=True,
                )
            ]

        return self._wrap("query", query)

    def get_embeddings(self, collection: str, ids: list[str]) -> dict[str, list[float]]:
        """Stored vectors by id (missing ids are simply absent from the result)."""
        if not ids:
            return {}

        def get() -> dict[str, list[float]]:
            col = self.client.get_collection(collection, embedding_function=None)
            res = col.get(ids=ids, include=["embeddings"])
            return {
                i: [float(x) for x in e] for i, e in zip(res["ids"], res["embeddings"], strict=True)
            }

        return self._wrap("get", get)

    def drop(self, collection: str) -> None:
        def drop() -> None:
            try:
                self.client.delete_collection(collection)
            except CollectionNotFoundError:
                return  # already gone

        self._wrap("drop", drop)
