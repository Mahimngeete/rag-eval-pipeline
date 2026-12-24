"""Indexing API end to end: real SQLite + real Chroma, fake (deterministic) embeddings."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import ConflictError
from app.db.migrate import upgrade_to_head
from app.db.models import Document, DocumentStatus, IndexStatus
from app.db.session import get_sessionmaker, init_engine
from app.services.embeddings.base import EmbeddingProvider, EmbeddingSpec
from app.services.indexing.service import IndexPlan, request_indexing
from app.services.vectorstore.chroma import VectorStore
from tests.fakes.providers import HashingEmbeddingProvider
from tests.fixtures.builders import make_pdf

PDF = "application/pdf"


class Flaky(HashingEmbeddingProvider):
    """Fails on the Nth embed_documents call (to test rollback)."""

    fail_on: int | None = None

    def embed_documents(self, texts):  # noqa: ANN001, ANN201
        if self.fail_on is not None and len(self.calls) + 1 == self.fail_on:
            self.calls.append(-1)
            from app.core.errors import ProviderError

            raise ProviderError("simulated provider outage")
        return super().embed_documents(texts)


class WrongDim(EmbeddingProvider):
    """Declares 16 dimensions but returns 8 - must never reach Chroma."""

    @property
    def spec(self) -> EmbeddingSpec:
        return EmbeddingSpec("fake", "wrong-dim", 16)

    def embed_documents(self, texts):  # noqa: ANN001, ANN201
        return [[1.0] * 8 for _ in texts]

    def embed_query(self, text):  # noqa: ANN001, ANN201
        return [1.0] * 8


@pytest.fixture
def env(settings: Settings) -> Iterator[tuple[TestClient, dict]]:
    from app.main import create_app

    settings.index_batch_size = 4
    app = create_app(settings)
    made: dict[str, EmbeddingProvider] = {}

    def factory(e):  # noqa: ANN001, ANN202
        made[e.model] = WrongDim() if e.model == "wrong-dim" else Flaky(32, model=e.model)
        return made[e.model]

    app.state.embedding_registry.register("fake", factory, require_catalog=False)
    with TestClient(app) as c:
        yield c, made


def _upload(client, name="doc.pdf", pages=3, word="refund"):
    bodies = [
        "\n".join(
            f"Page {p} line {i}: the {word} rule {p * 10 + i} applies to orders."
            for i in range(1, 7)
        )
        for p in range(1, pages + 1)
    ]
    r = client.post("/api/documents/upload", files=[("files", (name, make_pdf(bodies), PDF))])
    doc = r.json()["results"][0]["document"]
    assert doc["status"] == "processed", doc
    return doc


def _index(client, doc_id, model="m1", strategy="fixed", force=False, **params):
    return client.post(
        f"/api/documents/{doc_id}/index",
        json={
            "chunking": {
                "strategy": strategy,
                "params": params or {"chunk_size": 200, "chunk_overlap": 20},
            },
            "embedding": {"provider": "fake", "model": model},
            "force": force,
        },
    )


def test_index_then_reuse_identical_config_without_embedding(env):
    client, made = env
    doc = _upload(client)
    r = _index(client, doc["id"])
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["reused"] is False and body["job_id"]
    entry = body["entry"]
    assert entry["status"] == "indexed" and entry["chunk_count"] > 4
    assert entry["stats"]["batches"] == -(-entry["chunk_count"] // 4)  # batches of 4
    assert entry["stats"]["cache_misses"] == entry["chunk_count"]
    job = client.get(f"/api/jobs/{body['job_id']}").json()
    assert job["status"] == "succeeded" and job["progress"] == job["total"] == entry["chunk_count"]

    calls_before = list(made["m1"].calls)
    r2 = _index(client, doc["id"])
    assert r2.status_code == 200 and r2.json()["reused"] is True and r2.json()["job_id"] is None
    assert r2.json()["index"]["index_id"] == body["index"]["index_id"]
    assert made["m1"].calls == calls_before  # nothing re-embedded

    idx = client.get("/api/indexes").json()
    assert len(idx) == 1
    s = idx[0]
    assert s["vectors_in_store"] == s["chunks_indexed"] == entry["chunk_count"]
    assert s["documents_indexed"] == 1 and s["embedding_dimension"] == 32
    assert s["embedding_model"] == "m1" and s["collection_name"] == f"rb_{s['index_id']}"


def test_force_reindex_replaces_vectors_and_uses_cache(env):
    client, made = env
    doc = _upload(client)
    first = _index(client, doc["id"]).json()
    n = first["entry"]["chunk_count"]
    calls = len(made["m1"].calls)
    r = _index(client, doc["id"], force=True)
    assert r.status_code == 202
    e = r.json()["entry"]
    assert e["status"] == "indexed" and e["chunk_count"] == n
    assert e["stats"]["cache_hits"] == n and e["stats"]["cache_misses"] == 0
    assert e["stats"]["chunks_reused"] is True
    assert len(made["m1"].calls) == calls  # all vectors came from the cache
    # The speed measurement is not replaced by a cache-only run (that would read ~0 ms).
    assert e["stats"]["measured_chunks"] == n and e["stats"]["measurement_from_previous_run"]
    assert e["stats"]["measured_embed_ms"] == first["entry"]["stats"]["measured_embed_ms"]
    detail = client.get(f"/api/indexes/{first['index']['index_id']}").json()
    assert detail["vectors_in_store"] == n  # replaced, not duplicated
    assert detail["measured_chunks"] == n


def test_different_configs_get_isolated_indexes(env):
    client, _made = env
    doc = _upload(client)
    a = _index(client, doc["id"], model="m1").json()
    b = _index(client, doc["id"], model="m2").json()
    c = _index(client, doc["id"], model="m1", chunk_size=300, chunk_overlap=0).json()
    ids = {a["index"]["index_id"], b["index"]["index_id"], c["index"]["index_id"]}
    assert len(ids) == 3
    assert a["index"]["chunking_config_id"] == b["index"]["chunking_config_id"]
    assert a["index"]["embedding_config_id"] != b["index"]["embedding_config_id"]
    assert len(client.get(f"/api/documents/{doc['id']}/indexes").json()) == 3
    summaries = {s["index_id"]: s for s in client.get("/api/indexes").json()}
    for x in (a, b, c):
        assert summaries[x["index"]["index_id"]]["vectors_in_store"] == x["entry"]["chunk_count"]


def test_provider_failure_mid_document_rolls_back_vectors(env):
    client, made = env
    doc = _upload(client)
    client.app.state.embedding_registry.get("fake", "m1")  # create instance
    made["m1"].fail_on = 2  # second batch fails
    r = _index(client, doc["id"])
    e = r.json()["entry"]
    assert e["status"] == "failed" and "simulated provider outage" in e["error"]
    assert e["stats"]["error_code"] == "provider_error" and e["chunk_count"] == 0
    assert client.get(f"/api/jobs/{r.json()['job_id']}").json()["status"] == "failed"
    s = client.get("/api/indexes").json()[0]
    assert s["vectors_in_store"] == 0 and s["documents_failed"] == 1  # no half document
    made["m1"].fail_on = None
    retry = _index(client, doc["id"])
    assert retry.json()["entry"]["status"] == "indexed"  # failed entries are re-indexable


def test_dimension_mismatch_never_reaches_chroma(env):
    client, _made = env
    doc = _upload(client)
    e = _index(client, doc["id"], model="wrong-dim").json()["entry"]
    assert e["status"] == "failed" and e["stats"]["error_code"] == "embedding_dimension_mismatch"
    assert client.get("/api/indexes").json()[0]["vectors_in_store"] == 0


def test_unknown_or_unavailable_models_are_rejected_not_substituted(client):
    doc = _upload(client)
    r = client.post(
        f"/api/documents/{doc['id']}/index",
        json={"embedding": {"provider": "gemini", "model": "gemini-embedding-001"}},
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "embedding_provider_unavailable"
    r = client.post(
        f"/api/documents/{doc['id']}/index",
        json={"embedding": {"provider": "fastembed", "model": "nope"}},
    )
    assert r.status_code == 503  # fastembed disabled in tests -> unavailable, not swapped
    assert client.get("/api/indexes").json() == []


def test_delete_and_reprocess_purge_vectors(env):
    client, _made = env
    doc = _upload(client)
    other = _upload(client, name="other.pdf", word="shipping")
    _index(client, doc["id"])
    _index(client, other["id"])
    s = client.get("/api/indexes").json()[0]
    total = s["vectors_in_store"]

    r = client.post(f"/api/documents/{doc['id']}/process")
    assert r.status_code == 202
    s = client.get("/api/indexes").json()[0]
    assert s["documents_indexed"] == 1 and s["vectors_in_store"] < total
    assert client.get(f"/api/documents/{doc['id']}/indexes").json() == []
    again = _index(client, doc["id"]).json()
    assert again["reused"] is False and again["entry"]["status"] == "indexed"

    assert client.delete(f"/api/documents/{other['id']}").status_code == 204
    s = client.get("/api/indexes").json()[0]
    assert s["vectors_in_store"] == again["entry"]["chunk_count"]


def test_delete_index_drops_collection_but_keeps_chunks(env):
    client, _made = env
    doc = _upload(client)
    body = _index(client, doc["id"]).json()
    index_id = body["index"]["index_id"]
    assert client.delete(f"/api/indexes/{index_id}").status_code == 204
    assert client.get(f"/api/indexes/{index_id}").status_code == 404
    assert client.delete(f"/api/indexes/{index_id}").status_code == 404
    r = _index(client, doc["id"]).json()
    assert r["entry"]["stats"]["chunks_reused"] is True  # chunks survived


def test_active_indexing_conflicts(env):
    from app.db.models import IndexDocument, IndexStatus
    from app.db.session import get_sessionmaker

    client, _made = env
    doc = _upload(client)
    index_id = _index(client, doc["id"]).json()["index"]["index_id"]
    with get_sessionmaker()() as s:
        e = s.query(IndexDocument).filter_by(index_id=index_id).one()
        e.status = IndexStatus.INDEXING
        s.commit()
    assert _index(client, doc["id"], force=True).status_code == 409
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 409
    assert client.delete(f"/api/indexes/{index_id}").status_code == 409


def test_semantic_chunking_index_with_fake_provider(env):
    client, _made = env
    doc = _upload(client)
    r = _index(
        client,
        doc["id"],
        strategy="semantic",
        min_chunk_chars=50,
        embedding={"provider": "fake", "model": "m1"},
    )
    assert r.status_code == 202, r.text
    assert r.json()["entry"]["status"] == "indexed"


def test_validation_errors(env):
    client, _made = env
    doc = _upload(client)
    r = client.post(
        f"/api/documents/{doc['id']}/index",
        json={
            "chunking": {"strategy": "fixed", "params": {"chunk_size": 100, "chunk_overlap": 500}},
            "embedding": {"provider": "fake", "model": "m1"},
        },
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_chunking_params"
    r = client.post(
        f"/api/documents/{doc['id']}/index",
        json={"embedding": {"provider": "fake", "model": "m1"}, "distance_metric": "manhattan"},
    )
    assert r.status_code == 422
    assert (
        client.post(
            "/api/documents/nope/index", json={"embedding": {"provider": "fake", "model": "m1"}}
        ).status_code
        == 404
    )


def test_providers_endpoint(client):
    body = client.get("/api/embeddings/providers").json()
    assert body["device"] == "cpu" and body["cache_enabled"] is True
    assert body["providers"] == []  # all real providers disabled in tests


def test_documents_report_searchable_status_and_failed_indexes_are_not_usable(env):
    """Regression: a processed (even chunk-previewed) document is not searchable until it is
    indexed; the documents API must say so, and failed entries must never look usable."""
    client, made = env
    a = _upload(client, "a.pdf")
    listed = {d["id"]: d for d in client.get("/api/documents").json()}
    assert listed[a["id"]]["indexing"] == {"indexed": 0, "in_progress": 0, "failed": 0}
    client.post(f"/api/chunks/{a['id']}/preview", json={"strategy": "fixed", "params": None})
    assert client.get("/api/indexes").json() == []  # previews create nothing searchable

    ok = _index(client, a["id"], model="m1").json()
    assert ok["entry"]["status"] == "indexed"
    b = _upload(client, "b.pdf", word="warranty")
    client.app.state.embedding_registry.get("fake", "m2")
    made["m2"].fail_on = 1
    bad = _index(client, b["id"], model="m2").json()
    assert bad["entry"]["status"] == "failed" and bad["entry"]["error"]

    listed = {d["id"]: d for d in client.get("/api/documents").json()}
    assert listed[a["id"]]["indexing"] == {"indexed": 1, "in_progress": 0, "failed": 0}
    assert listed[b["id"]]["indexing"] == {"indexed": 0, "in_progress": 0, "failed": 1}
    assert client.get(f"/api/documents/{b['id']}").json()["indexing"]["failed"] == 1

    by_id = {i["index_id"]: i for i in client.get("/api/indexes").json()}
    good, broken = by_id[ok["index"]["index_id"]], by_id[bad["index"]["index_id"]]
    assert good["documents_indexed"] == 1 and good["vectors_in_store"] == ok["entry"]["chunk_count"]
    # The failed index has no searchable document (the Playground lists documents_indexed > 0).
    assert broken["documents_indexed"] == 0 and broken["documents_failed"] == 1
    assert broken["vectors_in_store"] == 0
    detail = client.get(f"/api/indexes/{good['index_id']}").json()
    assert [(d["document_id"], d["status"]) for d in detail["documents"]] == [(a["id"], "indexed")]


def test_concurrent_identical_request_is_a_conflict_not_a_crash(settings, monkeypatch):
    """Two identical requests can both see "no entry"; the unique constraint decides."""
    settings.ensure_dirs()
    upgrade_to_head(settings.resolved_database_url)
    init_engine(settings.resolved_database_url)
    with get_sessionmaker()() as s:
        doc = Document(
            filename="a.txt",
            original_filename="a.txt",
            file_type="txt",
            sha256="0" * 64,
            storage_path="a.txt",
            size_bytes=1,
            status=DocumentStatus.PROCESSED,
        )
        s.add(doc)
        s.commit()
        plan = IndexPlan("fixed", {}, "cc", EmbeddingSpec("fake", "m", 4), "ec", "cosine", "idx")
        store = VectorStore(str(settings.chroma_dir))
        first = request_indexing(s, store, doc, plan, force=False)
        assert first.entry.status == IndexStatus.QUEUED
        with monkeypatch.context() as m:
            m.setattr(s, "scalar", lambda *_a, **_k: None)  # the other request's view
            with pytest.raises(ConflictError):
                request_indexing(s, store, doc, plan, force=False)
