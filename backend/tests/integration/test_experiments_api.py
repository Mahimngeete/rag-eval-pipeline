"""Experiments end to end: immutable configurations, evaluation runs, failure handling,
reproducibility, comparisons and exports.

Real SQLite + Chroma + BM25; deterministic fakes for embeddings, the generator, the judge and
the reranker. Expected metric values are derived by hand from the fixed fake verdicts.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import ProviderError
from app.services.evaluation import retrieval_metrics as rm
from tests.fakes.providers import HashingEmbeddingProvider, JudgeLLM, OverlapReranker, RoutedLLM
from tests.integration.test_rag_api import PAGES, index, upload

ANSWERS = {
    "refunds": (
        "Refunds are paid to the original payment method within 5 business days [1].",
        False,
    ),
    "shipping": ("Standard shipping takes 3 to 7 business days [1].", False),
    "france": ("I can't answer this from the documents.", True),
    "water": ("Water damage is not covered by the warranty [1].", False),
    "conflict": ("Refunds take 5 business days [1].", False),
}


def question_of(messages) -> str:  # noqa: ANN001
    m = re.search(r"<question>(.*?)</question>", messages[-1].content, re.S)
    assert m, "the answer prompt must delimit the question"
    return m.group(1)


def answer(messages) -> str:  # noqa: ANN001
    q = question_of(messages).casefold()
    key = next(k for k in ANSWERS if k in q)
    text, insufficient = ANSWERS[key]
    return json.dumps({"answer": text, "insufficient_context": insufficient})


class Models:
    def __init__(self) -> None:
        self.generator = RoutedLLM(answer)
        self.judge = JudgeLLM()
        self.fail_generator: Exception | None = None
        self.fail_on: str | None = None

    def get(self, entry):  # noqa: ANN001, ANN201
        return self.judge if entry.model == "judge" else self.generator


@pytest.fixture
def rig(settings: Settings) -> Iterator[dict]:
    from app.main import create_app

    app = create_app(settings)
    models = Models()
    app.state.embedding_registry.register(
        "fake", lambda e: HashingEmbeddingProvider(64, model=e.model), require_catalog=False
    )
    app.state.llm_registry.register("fake", models.get, require_catalog=False)
    app.state.reranker_registry.register("fake", lambda e: OverlapReranker(), require_catalog=False)
    with TestClient(app) as c:
        doc = upload(c, "policy.pdf", PAGES)
        iid = index(c, doc["id"])
        yield {"client": c, "models": models, "doc": doc, "index_id": iid}


def make_dataset(c, doc_id, extra=()):  # noqa: ANN001, ANN201
    ds = c.post("/api/datasets", json={"name": "policy"}).json()
    questions = [
        {
            "external_id": "refunds",
            "question": "How long do refunds take?",
            "expected_answer": "Refunds are paid within 5 business days.",
            "difficulty": "easy",
            "relevant": [{"document_id": doc_id, "pages": [1], "grade": 3}],
        },
        {
            "external_id": "shipping",
            "question": "How long does standard shipping take?",
            "expected_answer": "3 to 7 business days.",
            "difficulty": "medium",
            "relevant": [{"document_id": doc_id, "pages": [2], "grade": 2}],
        },
        {
            "external_id": "france",
            "question": "What is the capital of France?",
            "question_type": "out_of_scope",
        },
        {
            "external_id": "water",
            "question": "Is water damage covered by the warranty?",
            "difficulty": "hard",
            "relevant": [{"document_id": doc_id, "pages": [3]}],
        },
        *extra,
    ]
    for q in questions:
        r = c.post(f"/api/datasets/{ds['id']}/questions", json=q)
        assert r.status_code == 201, r.text
    return ds["id"]


NO_RERANK = {"rerank": {"enabled": False}}
GEN = {"provider": "fake", "model": "routed"}
JUDGE = {"provider": "fake", "model": "judge"}


def create(c, expect=201, **body):  # noqa: ANN001, ANN201
    r = c.post("/api/experiments", json={"name": "exp", **body})
    assert r.status_code == expect, r.text
    return r.json()


def run(c, exp_id, expect=202):  # noqa: ANN001, ANN201
    r = c.post(f"/api/experiments/{exp_id}/runs")
    assert r.status_code == expect, r.text
    if expect != 202:
        return r.json()
    return c.get(f"/api/runs/{r.json()['id']}").json()  # inline jobs: already finished


def results(c, run_id):  # noqa: ANN001, ANN201
    return {r["question"]["external_id"]: r for r in c.get(f"/api/runs/{run_id}/results").json()}


# ----------------------------------------------------------------------------- retrieval


def test_retrieval_experiment_metrics(rig):
    c, doc = rig["client"], rig["doc"]
    mislabelled = {
        "external_id": "mislabel",
        "question": "Is accidental damage covered?",
        "difficulty": "easy",
        "expected_answer": "no",
        "relevant": [{"document_id": doc["id"], "pages": [2]}],
    }
    ds = make_dataset(c, doc["id"], [mislabelled])
    exp = create(
        c,
        dataset_id=ds,
        index_id=rig["index_id"],
        mode="retrieval",
        retrieval={"method": "bm25", "top_k": 3, **NO_RERANK},
        k_values=[1, 3, 10],
    )
    assert exp["warnings"] and "k=[10]" in exp["warnings"][0]
    cfg = exp["configuration"]
    assert cfg["k_values"] == [1, 3] and cfg["generation"] is None and cfg["judge"] is None
    assert cfg["retrieval"]["document_ids"] == [doc["id"]]  # frozen, not "all"
    assert len(cfg["corpus"][0]["sha256"]) == 64 and cfg["corpus"][0]["filename"] == "policy.pdf"
    assert exp["question_count"] == 5 and exp["dataset_version"] == 6

    r = run(c, exp["id"])
    assert r["status"] == "completed" and r["n_ok"] == 5
    res = results(c, r["id"])
    # Each page is one chunk; BM25 ranks the labelled page first for these two questions.
    for key, grade in (("refunds", 3), ("shipping", 2)):
        rmx = res[key]["retrieval_metrics"]
        assert res[key]["retrieved_chunks"][0]["grade"] == grade
        assert rmx["ground_truth"] == "page" and rmx["first_relevant_rank"] == 1
        assert rmx["relevant_in_corpus"] == 1
        v = rmx["values"]
        assert v["hit@1"] == v["recall@1"] == v["mrr@1"] == v["map@1"] == v["ndcg@1"] == 1.0
        assert v["precision@3"] == pytest.approx(1 / 3)  # 1 relevant chunk exists, k = 3
        assert v["evidence_recall@3"] == 1.0
        assert res[key]["failure_tags"] == []
    # The stored per-rank grades reproduce the stored metrics exactly.
    for key in ("refunds", "shipping", "mislabel"):
        grades = [ch["grade"] for ch in res[key]["retrieved_chunks"]]
        rel = res[key]["retrieval_metrics"]
        ideal = [3 if key == "refunds" else 2 if key == "shipping" else 1] * rel[
            "relevant_in_corpus"
        ]
        expected = rm.compute_all(grades, ideal, [1, 3])
        assert {k: rel["values"][k] for k in expected} == pytest.approx(expected), key
    # "accidental damage" only matches the warranty page; the label says page 2 -> a miss.
    miss = res["mislabel"]
    assert miss["retrieval_metrics"]["values"]["hit@3"] == 0.0
    assert miss["failure_tags"] == ["retrieval_miss"]
    oos = res["france"]["retrieval_metrics"]
    assert oos["values"] == {} and oos["reason"] == "out_of_scope"

    agg = r["aggregate"]
    assert agg["retrieval"]["hit@3"]["n"] == 4  # refunds, shipping, water, mislabel
    assert agg["retrieval_excluded"] == {"out_of_scope": 1}
    assert agg["failure_tags"]["retrieval_miss"] >= 1
    assert agg["refusal"]["outcomes"] == {}  # retrieval-only: no answers, no refusals
    assert rig["models"].generator.calls == [] and rig["models"].judge.calls == []
    # Failure filter on the results endpoint
    missed = c.get(f"/api/runs/{r['id']}/results", params={"failure_tag": "retrieval_miss"})
    assert "mislabel" in {x["question"]["external_id"] for x in missed.json()}


# ----------------------------------------------------------------------------- end to end


def test_end_to_end_run_with_judge(rig):
    c, doc = rig["client"], rig["doc"]
    conflict = {
        "external_id": "conflict",
        "question": "Is there a conflict about refunds?",
        "question_type": "conflicting",
        "expected_answer": "Sources disagree.",
        "difficulty": "hard",
        "relevant": [{"document_id": doc["id"], "pages": [1, 3]}],
    }
    ds = make_dataset(c, doc["id"], [conflict])
    exp = create(
        c,
        dataset_id=ds,
        index_id=rig["index_id"],
        retrieval={"method": "hybrid", "top_k": 3, **NO_RERANK},
        generation=GEN,
        judge=JUDGE,
        k_values=[1, 3],
    )
    cfg = exp["configuration"]
    assert cfg["judge"]["model"] == "judge" and cfg["judge"]["same_as_generator"] is False
    assert cfg["prompt_versions"] == {
        "answer": "grounded_answer_v1",
        "rewrite": "query_rewrite_v1",
        "judge": "judge_v1",
    }
    r = run(c, exp["id"])
    assert r["status"] == "completed", r
    assert r["environment"]["packages"]["chromadb"] and r["environment"]["dataset_hash"]
    res = results(c, r["id"])

    refunds = res["refunds"]
    assert refunds["answer_status"] == "grounded"
    assert refunds["refusal"]["outcome"] == "answered"
    am = refunds["answer_metrics"]
    assert am["faithfulness"]["value"] == 0.5
    assert am["answer_correctness"]["value"] == pytest.approx(1 / 1.5)
    assert am["answer_relevancy"]["value"] == 1.0
    assert am["context_recall"]["value"] == 0.5
    assert am["citation_accuracy"]["value"] == 1.0
    assert "conflict_handling" not in am
    assert set(refunds["failure_tags"]) == {"unfaithful_answer"}
    assert refunds["token_usage"]["input_tokens"] == 100
    assert refunds["token_usage"]["judge_input_tokens"] == 50 * 6  # six judge metrics apply
    assert refunds["est_cost_usd"] is None  # no prices configured

    france = res["france"]
    assert france["refusal"]["outcome"] == "correct_refusal"
    assert france["answer_metrics"]["faithfulness"]["status"] == "not_applicable"
    # A refusal is judged by the refusal metrics; answer-quality metrics do not apply to it.
    assert france["answer_metrics"]["answer_correctness"]["status"] == "not_applicable"
    assert france["failure_tags"] == []

    water = res["water"]  # no expected answer: reference metrics are not scorable
    for m in ("answer_correctness", "context_recall", "context_precision"):
        assert water["answer_metrics"][m]["status"] == "missing_ground_truth"
    assert water["answer_metrics"]["faithfulness"]["status"] == "ok"

    assert res["conflict"]["answer_metrics"]["conflict_handling"]["value"] == 0.0
    assert "conflict_not_acknowledged" in res["conflict"]["failure_tags"]

    agg = r["aggregate"]
    assert agg["answer"]["faithfulness"] | {"ci95": None, "std": None} == {
        "mean": 0.5,
        "n": 4,
        "ci95": None,
        "std": None,
    }
    assert agg["answer"]["answer_correctness"]["n"] == 3  # refunds, shipping, conflict
    assert agg["answer_status"]["answer_correctness"] == {
        "ok": 3,
        "missing_ground_truth": 1,
        "not_applicable": 1,
    }
    ref = agg["refusal"]
    assert ref["correct_refusal_rate"] == 1.0 and ref["false_refusal_rate"] == 0.0
    assert ref["unsupported_answer_rate"] == 1.0  # every answered question had a 0.5
    assert ref["conflict_acknowledged_rate"] == 0.0
    assert agg["tokens"]["input"] == 100 * 5  # 5 questions; the refusal also called the LLM
    assert agg["by_difficulty"]["easy"]["n"] == 1

    # Detail endpoint: full chunk texts and the compact pipeline trace for drill-down.
    detail = c.get(f"/api/runs/{r['id']}/results/{refunds['id']}").json()
    assert detail["retrieved_chunks"][0]["text"].startswith("Refund policy")
    assert detail["trace"]["generation"]["model"] == "routed"
    assert "text" not in detail["trace"]["retrieval"]["results"][0]
    listed = c.get(f"/api/runs/{r['id']}/results").json()[0]
    assert listed["trace"] is None and "text" not in listed["retrieved_chunks"][0]


def test_judge_failures_are_recorded_per_question(rig):
    c, doc = rig["client"], rig["doc"]
    calls = {"n": 0}

    def flaky(messages):  # noqa: ANN001, ANN202
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderError("judge upstream 500", code="provider_error")
        return "definitely not json"

    rig["models"].judge.overrides["faithfulness"] = flaky
    ds = make_dataset(c, doc["id"])
    exp = create(
        c,
        dataset_id=ds,
        index_id=rig["index_id"],
        retrieval=NO_RERANK,
        generation=GEN,
        judge=JUDGE,
        judge_metrics=["faithfulness", "answer_relevancy"],
    )
    r = run(c, exp["id"])
    assert r["status"] == "completed"  # judge problems never fail the question
    res = results(c, r["id"])
    statuses = sorted(x["answer_metrics"]["faithfulness"]["status"] for x in res.values())
    assert statuses == [
        "judge_error",
        "judge_invalid_response",
        "judge_invalid_response",
        "not_applicable",
    ]
    assert all(
        x["answer_metrics"]["answer_relevancy"]["status"] in ("ok", "not_applicable")
        for x in res.values()
    )
    agg = r["aggregate"]
    assert "faithfulness" not in agg["answer"]  # nothing scorable -> no mean at all
    assert agg["answer_status"]["faithfulness"]["judge_invalid_response"] == 2
    assert agg["failure_tags"]["judge_failed"] == 3


def test_generator_failures_fail_questions_and_fatal_errors_stop_the_run(rig):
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
    assert r["status"] == "completed_with_errors" and r["n_failed"] == 1
    res = results(c, r["id"])
    assert res["shipping"]["execution_status"] == "failed"
    assert res["shipping"]["error"].startswith("provider_unavailable")
    assert res["shipping"]["failure_tags"] == ["execution_error"]
    assert r["aggregate"]["n_ok"] == 3

    def auth_error(messages):  # noqa: ANN001, ANN202
        raise ProviderError("invalid API key", code="provider_auth_error")

    gen._answer = auth_error  # noqa: SLF001
    r2 = run(c, exp["id"])
    assert r2["status"] == "aborted" and r2["n_failed"] == 1
    assert "provider_auth_error" in r2["error"] and r2["aggregate"]["n_not_run"] == 3
    exp_now = c.get(f"/api/experiments/{exp['id']}").json()
    assert exp_now["status"] == "aborted" and len(exp_now["runs"]) == 2  # history kept


def test_unavailable_models_fail_before_running(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    # Defined against a catalog model whose provider has no key in this environment.
    exp = create(
        c,
        dataset_id=ds,
        index_id=rig["index_id"],
        retrieval=NO_RERANK,
        generation={"provider": "groq", "model": "openai/gpt-oss-120b"},
        judge={"provider": "gemini", "model": "gemini-3.5-flash-lite"},
    )
    r = c.post(f"/api/experiments/{exp['id']}/runs")
    assert r.status_code == 503 and r.json()["error"]["code"] == "llm_provider_unavailable"
    assert c.get(f"/api/experiments/{exp['id']}").json()["runs"] == []


# ----------------------------------------------------------------------------- immutability


def test_configurations_are_immutable_and_hashed(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    body = {
        "dataset_id": ds,
        "index_id": rig["index_id"],
        "mode": "retrieval",
        "retrieval": {"method": "dense", **NO_RERANK},
    }
    a = create(c, **body)
    again = create(c, expect=200, **{**body, "name": "another name"})
    assert again["id"] == a["id"] and again["reused"] is True
    b = create(
        c, **{**body, "retrieval": {"method": "dense", "top_k": 3, **NO_RERANK}}, k_values=[1, 3]
    )
    assert b["id"] != a["id"] and b["config_hash"] != a["config_hash"]

    # Only descriptive fields can change; configuration fields are rejected.
    assert c.patch(f"/api/experiments/{a['id']}", json={"name": "renamed"}).status_code == 200
    bad = c.patch(f"/api/experiments/{a['id']}", json={"configuration": {"mode": "x"}})
    assert bad.status_code == 422

    # Editing the dataset leaves the frozen snapshot alone and yields a new experiment.
    run(c, a["id"])
    c.post(f"/api/datasets/{ds}/questions", json={"question": "A new question?"})
    snap = c.get(f"/api/experiments/{a['id']}").json()
    assert len(snap["dataset_snapshot"]) == 4
    a2 = create(c, **body)
    assert a2["id"] != a["id"] and a2["question_count"] == 5
    assert a2["dataset_hash"] != a["dataset_hash"]

    # History is protected: datasets and indexes used by experiments cannot be deleted.
    r = c.delete(f"/api/datasets/{ds}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "dataset_in_use"
    r = c.delete(f"/api/indexes/{rig['index_id']}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "index_in_use"


def test_experiment_validation(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    empty = c.post("/api/datasets", json={"name": "empty"}).json()["id"]
    iid = rig["index_id"]

    def err(expect, **body):  # noqa: ANN001, ANN202
        r = c.post("/api/experiments", json={"name": "x", **body})
        assert r.status_code == expect, r.text
        return r.json()["error"]["code"]

    assert err(422, dataset_id=empty, index_id=iid) == "empty_dataset"
    assert err(404, dataset_id=ds, index_id="nope") == "not_found"
    assert err(422, dataset_id=ds, index_id=iid, mode="retrieval", generation=GEN) == (
        "invalid_experiment"
    )
    assert (
        err(422, dataset_id=ds, index_id=iid, generation=GEN, judge={**JUDGE, "model": "routed"})
        == "judge_same_as_generator"
    )
    assert (
        err(422, dataset_id=ds, index_id=iid, generation=GEN, judge_metrics=["faithfulness"])
        == "judge_required"
    )
    assert (
        err(
            422,
            dataset_id=ds,
            index_id=iid,
            mode="retrieval",
            retrieval={"top_k": 2, **NO_RERANK},
            k_values=[5],
        )
        == "invalid_k_values"
    )
    assert (
        err(
            422,
            dataset_id=ds,
            index_id=iid,
            generation={"provider": "fake", "model": "x"},
            judge={"provider": "nope", "model": "y"},
        )
        == "judge_model_unknown"
    )
    assert err(
        422,
        dataset_id=ds,
        index_id=iid,
        mode="retrieval",
        retrieval={"document_ids": ["not-indexed"], **NO_RERANK},
    ) == ("documents_not_indexed")
    self_judged = create(
        c,
        dataset_id=ds,
        index_id=iid,
        retrieval=NO_RERANK,
        generation=GEN,
        judge={**JUDGE, "model": "routed", "allow_same_model": True},
    )
    assert self_judged["configuration"]["judge"]["same_as_generator"] is True


def test_corpus_change_blocks_a_rerun(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    exp = create(c, dataset_id=ds, index_id=rig["index_id"], mode="retrieval", retrieval=NO_RERANK)
    assert c.delete(f"/api/documents/{doc['id']}").status_code == 204
    r = c.post(f"/api/experiments/{exp['id']}/runs")
    assert r.status_code == 409 and r.json()["error"]["code"] == "corpus_changed"


# ----------------------------------------------------------------------------- comparisons


def test_reruns_are_reproducible(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    exp = create(
        c, dataset_id=ds, index_id=rig["index_id"], retrieval=NO_RERANK, generation=GEN, judge=JUDGE
    )
    r1, r2 = run(c, exp["id"]), run(c, exp["id"])
    strip = ("latency_ms",)
    a1 = {k: v for k, v in r1["aggregate"].items() if k not in strip}
    a2 = {k: v for k, v in r2["aggregate"].items() if k not in strip}
    assert a1 == a2
    cmp = c.post("/api/compare", json={"run_ids": [r1["id"], r2["id"]]}).json()
    assert cmp["comparable"] is True
    assert {i["code"] for i in cmp["issues"]} == {"same_configuration"}
    for key, entry in cmp["metrics"].items():
        d = entry["vs_baseline"][r2["id"]]
        assert d["mean_diff"] == 0 and d["losses"] == d["wins"] == 0, key
        assert d["ties"] == entry["n"] and d["clear"] is False


def test_retrieval_matrix_and_paired_comparison(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    exps = c.post(
        "/api/experiments/retrieval-matrix",
        json={
            "dataset_id": ds,
            "index_id": rig["index_id"],
            "k_values": [1, 3],
            "retrieval": {"top_k": 3, "rerank": {"provider": "fake", "model": "overlap"}},
        },
    ).json()
    assert len(exps) == 6
    labels = sorted(e["name"].split(" · ")[1] for e in exps)
    assert labels == [
        "bm25",
        "bm25 + rerank",
        "dense",
        "dense + rerank",
        "hybrid",
        "hybrid + rerank",
    ]
    runs = {e["name"].split(" · ")[1]: run(c, e["id"])["id"] for e in exps}

    pair = c.post("/api/compare", json={"run_ids": [runs["dense"], runs["bm25"]]}).json()
    assert pair["config_diff"]["causal_factors"] == ["retrieval_method"]
    assert not pair["config_diff"]["confounded"]
    hit = pair["metrics"]["retrieval.hit@3"]
    assert hit["n"] == 3  # the out-of-scope question has no retrieval ground truth
    assert set(hit["means"]) == {runs["dense"], runs["bm25"]}
    d = hit["vs_baseline"][runs["bm25"]]
    assert d["wins"] + d["losses"] + d["ties"] == 3
    assert len(pair["questions"]) == 4 and pair["questions"][2]["question_type"] == "out_of_scope"

    everything = c.post("/api/compare", json={"run_ids": list(runs.values())}).json()
    assert everything["config_diff"]["confounded"] is True
    assert "confounded" in {i["code"] for i in everything["issues"]}

    png = c.get("/api/compare/report.png", params={"run_ids": [runs["dense"], runs["bm25"]]})
    assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_comparisons_refuse_different_question_sets(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    body = {
        "dataset_id": ds,
        "index_id": rig["index_id"],
        "mode": "retrieval",
        "retrieval": NO_RERANK,
    }
    r1 = run(c, create(c, **body)["id"])
    c.post(f"/api/datasets/{ds}/questions", json={"question": "Extra?"})
    r2 = run(c, create(c, **body)["id"])
    r = c.post("/api/compare", json={"run_ids": [r1["id"], r2["id"]]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_comparable"
    forced = c.post(
        "/api/compare", json={"run_ids": [r1["id"], r2["id"]], "allow_unpaired": True}
    ).json()
    assert forced["comparable"] is False and forced["metrics"] == {}
    assert forced["issues"][0]["code"] == "different_datasets"
    dup = c.post("/api/compare", json={"run_ids": [r1["id"], r1["id"]]})
    assert dup.status_code == 422


def test_exports(rig):
    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    exp = create(
        c, dataset_id=ds, index_id=rig["index_id"], retrieval=NO_RERANK, generation=GEN, judge=JUDGE
    )
    r = run(c, exp["id"])
    body = c.get(f"/api/runs/{r['id']}/export.csv")
    assert body.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(body.text)))
    assert len(rows) == 4 and {
        "hit@5",
        "faithfulness",
        "faithfulness_status",
        "failure_tags",
    } <= set(rows[0])
    by_id = {row["external_id"]: row for row in rows}
    assert by_id["france"]["refusal_outcome"] == "correct_refusal"
    assert by_id["refunds"]["faithfulness"] == "0.5"
    png = c.get(f"/api/runs/{r['id']}/report.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert c.get("/api/runs").json()[0]["id"] == r["id"]
    opts = c.get("/api/evaluation/options").json()
    assert "faithfulness" in opts["judge_metrics"] and "retrieval_miss" in opts["failure_tags"]


def test_interrupted_runs_are_marked(rig, settings):
    from app.db.models import EvaluationRun
    from app.db.session import get_sessionmaker
    from app.services.experiments.service import mark_interrupted_runs

    c, doc = rig["client"], rig["doc"]
    ds = make_dataset(c, doc["id"])
    exp = create(c, dataset_id=ds, index_id=rig["index_id"], mode="retrieval", retrieval=NO_RERANK)
    sf = get_sessionmaker()
    with sf() as s:
        s.add(EvaluationRun(experiment_id=exp["id"], status="running", n_total=4))
        s.commit()
    busy = c.post(f"/api/experiments/{exp['id']}/runs")
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "run_in_progress"
    assert mark_interrupted_runs(sf) == 1
    assert c.get(f"/api/experiments/{exp['id']}").json()["runs"][0]["status"] == "interrupted"
    assert c.delete(f"/api/experiments/{exp['id']}").status_code == 204
