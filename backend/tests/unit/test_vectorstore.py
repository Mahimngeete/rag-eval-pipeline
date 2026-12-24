"""VectorStore against a real (temporary) Chroma database."""

from __future__ import annotations

import pytest

from app.core.errors import StorageError
from app.services.embeddings.base import EmbeddingDimensionError
from app.services.vectorstore.chroma import CollectionSpec, VectorStore


@pytest.fixture
def store(tmp_path) -> VectorStore:
    return VectorStore(str(tmp_path / "chroma"))


def _spec(dim: int = 3, name: str = "rb_t") -> CollectionSpec:
    return CollectionSpec(name=name, dimension=dim, distance="cosine", metadata={"index_id": "t"})


def _meta(doc: str, i: int) -> dict:
    return {"document_id": doc, "chunk_index": i, "pages": [1, 2]}


def test_upsert_count_query_delete(store):
    spec = _spec()
    store.upsert(
        spec,
        ["a1", "a2", "b1"],
        [[1, 0, 0], [0.9, 0.1, 0], [0, 0, 1]],
        ["apple", "apricot", "banana"],
        [_meta("A", 0), _meta("A", 1), _meta("B", 0)],
    )
    assert store.count("rb_t") == 3 and store.count("rb_t", "A") == 2
    hits = store.query(spec, [1, 0, 0], k=2)
    assert [h.id for h in hits] == ["a1", "a2"] and hits[0].distance < 1e-6
    assert hits[0].metadata["pages"] == [1, 2] and hits[0].text == "apple"
    only_b = store.query(spec, [1, 0, 0], k=1, where={"document_id": "B"})
    assert [h.id for h in only_b] == ["b1"]
    store.upsert(spec, ["a1"], [[1, 0, 0]], ["apple v2"], [_meta("A", 0)])  # upsert = replace
    assert store.count("rb_t") == 3
    store.delete_document("rb_t", "A")
    assert store.count("rb_t") == 1 and store.count("rb_t", "A") == 0


def test_dimension_is_validated_before_any_write(store):
    spec = _spec(3)
    with pytest.raises(EmbeddingDimensionError):
        store.upsert(spec, ["x"], [[1, 0]], ["t"], [_meta("A", 0)])
    assert store.count("rb_t") == 0  # nothing written, collection not even created
    store.upsert(spec, ["x"], [[1, 0, 0]], ["t"], [_meta("A", 0)])
    # Same collection name, different dimension: refused using the stored dimension.
    with pytest.raises(EmbeddingDimensionError, match="holds 3-d"):
        store.upsert(_spec(4), ["y"], [[1, 0, 0, 0]], ["t"], [_meta("A", 1)])
    with pytest.raises(EmbeddingDimensionError):
        store.query(spec, [1, 0], k=1)
    assert store.count("rb_t") == 1


def test_missing_collections_and_drop_are_safe(store):
    assert store.count("rb_none") == 0
    store.delete_document("rb_none", "A")
    store.drop("rb_none")
    store.upsert(_spec(), ["x"], [[1, 0, 0]], ["t"], [_meta("A", 0)])
    store.drop("rb_t")
    store.drop("rb_t")
    assert store.count("rb_t") == 0


def test_missing_collection_is_empty_but_other_failures_are_reported(store, monkeypatch):
    """Regression: any Chroma failure used to be read as "no such collection" (0 vectors)."""
    store.delete_document("rb_missing", "A")
    store.drop("rb_missing")
    assert store.count("rb_missing") == 0

    class Broken:
        def get_collection(self, *_a, **_k):  # noqa: ANN202
            raise RuntimeError("disk I/O error")

    monkeypatch.setattr(VectorStore, "client", Broken())
    with pytest.raises(StorageError, match="disk I/O error"):
        store.count("rb_t")
    with pytest.raises(StorageError, match="disk I/O error"):
        store.delete_document("rb_t", "A")
