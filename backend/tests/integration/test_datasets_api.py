"""Evaluation datasets through the API: manual questions, CSV/JSON import, validation,
duplicates, missing ground truth and versioning."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest

from app.db.session import get_sessionmaker
from app.services.evaluation.datasets import compute_hash, questions_of
from tests.fixtures.builders import make_pdf

PAGES = ["Refund policy. Refunds take 5 days.", "Shipping takes 3 days.", "Warranty: one year."]


@pytest.fixture
def doc(client):  # noqa: ANN001, ANN201
    r = client.post(
        "/api/documents/upload",
        files=[("files", ("policy.pdf", make_pdf(PAGES), "application/pdf"))],
    )
    return r.json()["results"][0]["document"]


@pytest.fixture
def ds(client):  # noqa: ANN001, ANN201
    r = client.post("/api/datasets", json={"name": "Policy QA", "description": "hand-written"})
    assert r.status_code == 201, r.text
    return r.json()


def add(client, ds_id, expect=201, **q):  # noqa: ANN001, ANN201
    r = client.post(f"/api/datasets/{ds_id}/questions", json=q)
    assert r.status_code == expect, r.text
    return r.json()


def test_manual_questions_versions_and_issues(client, ds, doc):
    assert ds["version"] == 1 and ds["stats"]["questions"] == 0
    q = add(
        client,
        ds["id"],
        question="How long do refunds take?",
        expected_answer="5 days",
        difficulty="easy",
        relevant=[{"document_id": doc["id"], "pages": [1], "grade": 3}],
    )
    assert q["answerable"] and q["issues"] == []
    incomplete = add(client, ds["id"], question="Is shipping fast?")
    assert set(incomplete["issues"]) == {
        "missing_expected_answer",
        "missing_relevance_labels",
        "missing_difficulty",
    }
    oos = add(
        client, ds["id"], question="What is the capital of France?", question_type="out_of_scope"
    )
    assert oos["answerable"] is False and oos["issues"] == []  # refusal expected, no answer

    detail = client.get(f"/api/datasets/{ds['id']}").json()
    assert detail["version"] == 4 and len(detail["questions"]) == 3
    assert detail["stats"]["issues"]["missing_expected_answer"] == 1
    assert detail["stats"]["by_type"] == {"answerable": 2, "out_of_scope": 1}
    h1 = detail["content_hash"]

    # Editing a question bumps the version and changes the hash; renaming does not.
    r = client.put(
        f"/api/datasets/{ds['id']}/questions/{incomplete['id']}",
        json={
            "question": "Is shipping fast?",
            "expected_answer": "3 days",
            "difficulty": "medium",
            "relevant": [{"document_id": "policy.pdf", "pages": [2]}],
        },
    )
    assert r.status_code == 200 and r.json()["issues"] == []
    assert r.json()["relevant"][0]["document_id"] == doc["id"]  # filename resolved to id
    after = client.get(f"/api/datasets/{ds['id']}").json()
    assert after["version"] == 5 and after["content_hash"] != h1
    client.patch(f"/api/datasets/{ds['id']}", json={"name": "Renamed"})
    assert client.get(f"/api/datasets/{ds['id']}").json()["version"] == 5

    assert client.delete(f"/api/datasets/{ds['id']}/questions/{oos['id']}").status_code == 204
    assert client.get(f"/api/datasets/{ds['id']}").json()["version"] == 6


def test_question_validation(client, ds, doc):
    did = doc["id"]
    cases = [
        ({"question": ""}, "question"),
        ({"question": "q", "difficulty": "trivial"}, "difficulty"),
        ({"question": "q", "question_type": "maybe"}, "question_type"),
        ({"question": "q", "relevant": [{"document_id": did, "pages": [0]}]}, "1-based"),
        ({"question": "q", "relevant": [{"document_id": did, "pages": [9]}]}, "out of range"),
        ({"question": "q", "relevant": [{"document_id": "nope.pdf"}]}, "unknown document"),
        ({"question": "q", "relevant": [{"document_id": did, "grade": 5}]}, "grade"),
        ({"question": "q", "relevant_chunks": {"c1": 0}}, "grades 1-3"),
        (
            {"question": "q", "question_type": "out_of_scope", "relevant": [{"document_id": did}]},
            "out_of_scope",
        ),
        ({"question": "q", "unknown_field": 1}, "unknown_field"),
    ]
    for body, needle in cases:
        r = client.post(f"/api/datasets/{ds['id']}/questions", json=body)
        assert r.status_code == 422, (body, r.text)
        assert needle in json.dumps(r.json()), (needle, r.json())


def test_duplicates_are_rejected(client, ds):
    add(client, ds["id"], question="How long do refunds take?", external_id="Q1")
    r = client.post(
        f"/api/datasets/{ds['id']}/questions", json={"question": "  how LONG do refunds take  "}
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "duplicate_question"
    r = client.post(
        f"/api/datasets/{ds['id']}/questions", json={"question": "Other?", "external_id": "Q1"}
    )
    assert r.json()["error"]["code"] == "duplicate_external_id"


CSV = """id,question,expected_answer,document,pages,grade,difficulty,type
Q1,How long do refunds take?,5 days,policy.pdf,1,3,easy,answerable
Q2,How long does shipping take?,3 days,policy.pdf,2-3,2,Medium,answerable
Q3,What is the capital of France?,,,,,,out-of-scope
Q4,how long do refunds take,dup,policy.pdf,1,,easy,answerable
Q5,Bad page,x,policy.pdf,abc,,easy,answerable
Q6,Unknown doc,x,missing.pdf,1,,easy,answerable
Q7,No ground truth here,,,,,,answerable
"""


def test_csv_import_reports_every_row(client, ds, doc):
    url = f"/api/datasets/{ds['id']}/import"
    files = {"file": ("qa.csv", CSV.encode(), "text/csv")}
    dry = client.post(url, files=files, params={"dry_run": "true"}).json()
    assert dry["dry_run"] and dry["imported"] == 0 and dry["rows"] == 7
    assert dry["dataset"]["stats"]["questions"] == 0  # nothing written

    rep = client.post(url, files={"file": ("qa.csv", CSV.encode(), "text/csv")}).json()
    assert rep["imported"] == 4  # Q1, Q2, Q3, Q7
    assert [d["row"] for d in rep["duplicates"]] == [4]
    assert "duplicate of row 1" in rep["duplicates"][0]["errors"][0]
    bad = {e["row"]: e["errors"][0] for e in rep["invalid"]}
    assert "invalid page 'abc'" in bad[5] and "unknown document 'missing.pdf'" in bad[6]
    assert next(e for e in rep["invalid"] if e["row"] == 5)["question"] == "Bad page"
    warn = {e["row"]: e["errors"] for e in rep["warnings"]}
    assert set(warn[7]) == {
        "missing_expected_answer",
        "missing_relevance_labels",
        "missing_difficulty",
    }

    qs = client.get(f"/api/datasets/{ds['id']}").json()["questions"]
    q2 = next(q for q in qs if q["external_id"] == "Q2")
    assert q2["relevant"] == [
        {"document_id": doc["id"], "pages": [2, 3], "grade": 2, "page_grades": {}}
    ]
    assert q2["difficulty"] == "medium"
    assert next(q for q in qs if q["external_id"] == "Q3")["question_type"] == "out_of_scope"

    # Re-importing the same file adds nothing: everything is a duplicate of existing rows.
    again = client.post(url, files={"file": ("qa.csv", CSV.encode(), "text/csv")}).json()
    assert again["imported"] == 0 and len(again["duplicates"]) == 5


def test_json_import_export_roundtrip(client, ds, doc):
    data = {
        "questions": [
            {
                "external_id": "a",
                "question": "Refunds?",
                "expected_answer": "5 days",
                "relevant": [{"document_id": doc["id"], "pages": [1], "page_grades": {"1": 3}}],
                "difficulty": "easy",
            },
            {
                "question": "Conflict?",
                "question_type": "conflicting",
                "expected_answer": "both",
                "relevant": [{"document_id": doc["id"], "pages": [1, 3]}],
                "difficulty": "hard",
            },
            {
                "question": "Chunk-labelled",
                "relevant_chunks": {"abc123": 2},
                "difficulty": "easy",
                "expected_answer": "x",
            },
            "not an object",
        ]
    }
    rep = client.post(
        f"/api/datasets/{ds['id']}/import",
        files={"file": ("qa.json", json.dumps(data).encode(), "application/json")},
    )
    body = rep.json()
    assert body["imported"] == 3 and body["invalid"][0]["row"] == 4
    exported = client.get(f"/api/datasets/{ds['id']}/export").json()
    assert exported["version"] == 2 and len(exported["questions"]) == 3

    other = client.post("/api/datasets", json={"name": "copy"}).json()
    blob = json.dumps(exported).encode()
    rep2 = client.post(
        f"/api/datasets/{other['id']}/import",
        files={"file": ("copy.json", blob, "application/json")},
    ).json()
    assert rep2["imported"] == 3
    copy = client.get(f"/api/datasets/{other['id']}/export").json()
    assert copy["questions"] == exported["questions"]


@pytest.mark.parametrize(
    ("name", "content", "code"),
    [
        ("qa.csv", b"", "empty_file"),
        ("qa.csv", b"q,a\nx,y\n", "invalid_csv"),
        ("qa.json", b"{not json", "invalid_json"),
        ("qa.json", b'{"items": []}', "invalid_json"),
        ("qa.json", b"[]", "empty_file"),
        ("qa.xlsx", b"PK..", "unsupported_format"),
        ("qa.csv", "\ufffe".encode("utf-16"), "invalid_encoding"),
    ],
)
def test_import_rejects_unusable_files(client, ds, name, content, code):
    r = client.post(f"/api/datasets/{ds['id']}/import", files={"file": (name, content)})
    assert r.status_code == 422 and r.json()["error"]["code"] == code, r.text


def test_jsonl_import(client, ds):
    lines = b'{"question": "one?"}\n\n{"question": "two?"}\n{broken\n'
    rep = client.post(
        f"/api/datasets/{ds['id']}/import", files={"file": ("qa.jsonl", lines)}
    ).json()
    assert rep["imported"] == 2 and rep["invalid"][0]["row"] == 3


def test_missing_dataset_and_delete(client, ds):
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.delete(f"/api/datasets/{ds['id']}").status_code == 204
    assert client.get("/api/datasets").json() == []


def test_content_hash_is_the_same_after_a_reload(client, ds, doc):
    """Regression: page_grades keys were hashed as ints when saved and as strings when read."""
    pages = [f"Page {i} text." for i in range(1, 13)]
    long_doc = client.post(
        "/api/documents/upload",
        files=[("files", ("long.pdf", make_pdf(pages), "application/pdf"))],
    ).json()["results"][0]["document"]
    ref = {"document_id": long_doc["id"], "pages": [3, 10], "page_grades": {"3": 1, "10": 2}}
    add(client, ds["id"], question="Which pages?", relevant=[ref])
    stored = client.get(f"/api/datasets/{ds['id']}").json()["content_hash"]
    with get_sessionmaker()() as s:
        assert compute_hash(questions_of(s, ds["id"])) == stored


def test_name_cannot_be_set_to_null(client, ds):
    """Regression: an explicit null reached the NOT NULL column and returned a 500."""
    assert client.patch(f"/api/datasets/{ds['id']}", json={"name": None}).status_code == 422
    r = client.patch(f"/api/datasets/{ds['id']}", json={"description": None})
    assert r.status_code == 200 and r.json()["name"] == "Policy QA"


def test_timestamps_carry_a_timezone_when_read_back(client, ds):
    """Regression: SQLite values had no offset, so browsers showed UTC as local time."""
    created = datetime.fromisoformat(client.get("/api/datasets").json()[0]["created_at"])
    assert created.utcoffset() == timedelta(0)
    assert created == datetime.fromisoformat(ds["created_at"])
