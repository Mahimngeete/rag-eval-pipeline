from __future__ import annotations

from tests.fixtures.builders import make_pdf

PDF = "application/pdf"


def _doc(client, pages=5):
    bodies = [
        "\n".join(
            f"Page {p} line {i} explains refund rule number {p * 10 + i} in detail."
            for i in range(1, 9)
        )
        for p in range(1, pages + 1)
    ]
    r = client.post("/api/documents/upload", files=[("files", ("doc.pdf", make_pdf(bodies), PDF))])
    return r.json()["results"][0]["document"]


def _check_offsets(client, doc_id, chunks):
    """Chunk offsets + page spans from the pages endpoint must agree with chunk text."""
    pages = client.get(f"/api/documents/{doc_id}/pages").json()["pages"]
    spans = {
        p["page_number"]: (p["char_start"], p["char_end"], p["clean_text"])
        for p in pages
        if p["char_start"] is not None
    }
    for c in chunks:
        expected = [
            n for n, (s, e, _) in spans.items() if s < c["char_end"] and c["char_start"] < e
        ]
        assert c["pages"] == expected
        # Reconstruct the chunk's beginning from the page it starts on.
        s, _e, text = spans[c["page_start"]]
        local = c["char_start"] - s
        assert text[local : local + 20] == c["text"][:20]


def test_strategies_endpoint_reports_semantic_unavailable_without_provider(client):
    body = client.get("/api/chunks/strategies").json()
    by = {s["name"]: s for s in body["strategies"]}
    assert set(by) == {"fixed", "large", "semantic"}
    assert by["fixed"]["available"] and by["fixed"]["defaults"]["chunk_size"] == 800
    assert by["semantic"]["available"] is False and by["semantic"]["unavailable_reason"]
    assert "properties" in by["large"]["schema"]


def test_fixed_and_large_preview_with_exact_page_mapping(client):
    doc = _doc(client)
    for strategy, params in [
        ("fixed", {"chunk_size": 300, "chunk_overlap": 40}),
        ("large", {"chunk_size": 1200, "chunk_overlap": 100}),
    ]:
        r = client.post(
            f"/api/chunks/{doc['id']}/preview", json={"strategy": strategy, "params": params}
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["params"]["chunk_size"] == params["chunk_size"]
        assert body["stats"]["count"] == len(body["chunks"]) > 1
        assert body["stats"]["multi_page_chunks"] >= 1
        assert all(c["token_count"] is None or c["token_count"] > 0 for c in body["chunks"])
        assert all(c["char_count"] <= params["chunk_size"] for c in body["chunks"])
        _check_offsets(client, doc["id"], body["chunks"])


def test_invalid_params_give_structured_422(client):
    doc = _doc(client, 1)
    r = client.post(
        f"/api/chunks/{doc['id']}/preview",
        json={"strategy": "fixed", "params": {"chunk_size": 100, "chunk_overlap": 200}},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_chunking_params"
    r = client.post(f"/api/chunks/{doc['id']}/preview", json={"strategy": "magic"})
    assert r.status_code == 422


def test_semantic_preview_without_provider_is_503_not_fake_output(client):
    doc = _doc(client, 1)
    r = client.post(f"/api/chunks/{doc['id']}/preview", json={"strategy": "semantic"})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "embedding_provider_unavailable"


def test_semantic_preview_with_registered_provider(client_with_fake_embeddings):
    client = client_with_fake_embeddings
    doc = _doc(client, 3)
    r = client.post(
        f"/api/chunks/{doc['id']}/preview",
        json={
            "strategy": "semantic",
            "params": {
                "embedding": {"provider": "fake", "model": "hashing"},
                "min_chunk_chars": 100,
            },
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diagnostics"]["sentence_count"] > 1
    assert len(body["diagnostics"]["distances"]) == body["diagnostics"]["sentence_count"] - 1
    _check_offsets(client, doc["id"], body["chunks"])


def test_store_chunks_reuses_identical_config(client):
    doc = _doc(client, 2)
    req = {"strategy": "fixed", "params": {"chunk_size": 400, "chunk_overlap": 50}}
    first = client.post(f"/api/chunks/{doc['id']}", json=req).json()
    second = client.post(f"/api/chunks/{doc['id']}", json=req).json()
    assert first["created"] is True and second["created"] is False
    assert first["config_id"] == second["config_id"]
    preview = client.post(f"/api/chunks/{doc['id']}/preview", json=req).json()
    assert preview["config_id"] == first["config_id"]  # same identity in preview & storage

    listing = client.get(f"/api/chunks/{doc['id']}").json()
    assert [c["config_id"] for c in listing["configs"]] == [first["config_id"]]
    page = client.get(
        f"/api/chunks/{doc['id']}", params={"chunking_config_id": first["config_id"], "limit": 2}
    ).json()
    assert page["total"] == first["chunk_count"] and len(page["chunks"]) == 2
    assert page["chunks"][0]["id"] == preview["chunks"][0]["id"]
    assert page["chunks"][0]["pages"] == preview["chunks"][0]["pages"]

    missing = client.get(f"/api/chunks/{doc['id']}", params={"chunking_config_id": "nope"})
    assert missing.status_code == 404
