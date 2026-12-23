"""Overview: totals and activity from persisted data; provenance on every run; retrieval
overview only groups runs that differ in retrieval method / reranking alone."""

from __future__ import annotations

from tests.integration.test_experiments_api import (  # noqa: F401 - rig is a fixture
    GEN,
    JUDGE,
    NO_RERANK,
    create,
    make_dataset,
    rig,
    run,
)


def test_overview_empty(client):
    body = client.get("/api/overview").json()
    assert body["documents"] == {
        "total": 0,
        "processed": 0,
        "with_warnings": 0,
        "failed": 0,
        "in_progress": 0,
    }
    assert body["indexing"]["indexed_chunks"] == 0
    assert body["evaluation"]["runs"] == 0 and body["evaluation"]["datasets"] == 0
    assert body["recent_runs"] == [] and body["latest_results"] == []
    assert body["retrieval_overview"] is None and body["problems"] == []


def test_overview_with_runs(rig):  # noqa: F811 - imported fixture
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    matrix = c.post(
        "/api/experiments/retrieval-matrix",
        json={
            "dataset_id": ds,
            "index_id": rig["index_id"],
            "methods": ["dense", "bm25"],
            "rerank": [False, True],
            "retrieval": {"rerank": {"provider": "fake", "model": "overlap"}},
            "k_values": [1, 3],
        },
    )
    assert matrix.status_code == 201, matrix.text
    for exp in matrix.json():
        run(c, exp["id"])
    # A retrieval run under a different top_k must not be put next to the matrix runs.
    other = create(
        c,
        mode="retrieval",
        dataset_id=ds,
        index_id=rig["index_id"],
        retrieval={**NO_RERANK, "top_k": 3},
        k_values=[1, 3],
    )
    run(c, other["id"])
    e2e = create(
        c,
        dataset_id=ds,
        index_id=rig["index_id"],
        retrieval=NO_RERANK,
        generation=GEN,
        judge=JUDGE,
    )
    e2e_run = run(c, e2e["id"])

    body = c.get("/api/overview").json()
    assert body["documents"]["total"] == 1 and body["documents"]["processed"] == 1
    assert body["indexing"]["indexed_chunks"] > 0 and body["indexing"]["indexes"] == 1
    ev = body["evaluation"]
    assert ev["datasets"] == 1 and ev["questions"] == 4
    assert ev["experiments"] == 6 and ev["experiments_by_mode"] == {"retrieval": 5, "end_to_end": 1}
    assert ev["runs"] == 6 and ev["finished_runs"] == 6
    # Fake embeddings / generator / judge: nothing here is real model performance.
    assert ev["finished_real_runs"] == 0

    latest = body["recent_runs"][0]
    assert latest["run_id"] == e2e_run["id"]
    prov = latest["provenance"]
    assert prov["real"] is False and prov["inferred"] is False
    assert {p["role"]: p["real"] for p in prov["components"]} == {
        "embedding": False,
        "generator": False,
        "judge": False,
    }
    assert latest["headline"]["faithfulness"]["mean"] == 0.5  # fixed fake verdicts

    ov = body["retrieval_overview"]
    assert {v["label"] for v in ov["variants"]} == {
        "bm25",
        "bm25 + rerank",
        "dense",
        "dense + rerank",
    }
    assert ov["k"] == 3 and ov["top_k"] == 5 and ov["other_groups"] == 1
    assert ov["dataset"]["name"] == "policy"
    dense = next(v for v in ov["variants"] if v["label"] == "dense")
    assert set(dense["metrics"]) == {"hit", "mrr", "ndcg", "recall"}
    assert dense["metrics"]["hit"]["n"] == 3  # out-of-scope question excluded
    assert all(v["provenance"]["real"] is False for v in ov["variants"])


def test_problems_list_failures(rig):  # noqa: F811 - imported fixture
    from app.core.errors import ProviderError
    from tests.integration.test_experiments_api import question_of

    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    exp = create(c, dataset_id=ds, index_id=rig["index_id"], retrieval=NO_RERANK, generation=GEN)
    gen = rig["models"].generator
    ok_answer = gen._answer  # noqa: SLF001

    def one_transient(messages):  # noqa: ANN001, ANN202
        if "shipping" in question_of(messages):
            raise ProviderError("Groq returned 503", code="provider_unavailable")
        return ok_answer(messages)

    gen._answer = one_transient  # noqa: SLF001
    r = run(c, exp["id"])
    assert r["status"] == "completed_with_errors"
    problems = c.get("/api/overview").json()["problems"]
    run_problem = next(p for p in problems if p["kind"] == "run")
    assert run_problem["level"] == "warning"
    assert run_problem["detail"] == r["error"] == "1 question(s) failed"
    assert run_problem["link"] == f"/analytics?runs={r['id']}"
