"""Ground-truth resolution: page-level vs chunk-level, scope, grades, evidence coverage."""

from __future__ import annotations

from app.services.evaluation.relevance import ScopeChunk, ideal_grades, resolve_ground_truth

# Doc A: 3 chunks over 3 pages (chunk a2 spans pages 2-3). Doc B: 1 chunk.
SCOPE = [
    ScopeChunk("a1", "A", (1,)),
    ScopeChunk("a2", "A", (2, 3)),
    ScopeChunk("a3", "A", (3,)),
    ScopeChunk("b1", "B", (1,)),
]


def test_page_level_grades_take_the_best_overlapping_page():
    q = {"relevant": [{"document_id": "A", "pages": [2, 3], "grade": 1, "page_grades": {3: 3}}]}
    gt = resolve_ground_truth(q, SCOPE)
    assert gt.mode == "page"
    assert [gt.grade(c.chunk_id, c.document_id, c.pages) for c in SCOPE] == [0, 3, 3, 0]
    assert sorted(ideal_grades(gt, SCOPE)) == [3, 3]
    assert gt.evidence_units() == {("A", 2), ("A", 3)}
    # Retrieving only a3 covers page 3 but not page 2.
    assert gt.covered_units([SCOPE[2]]) == {("A", 3)}


def test_whole_document_label():
    gt = resolve_ground_truth({"relevant": [{"document_id": "B", "pages": [], "grade": 2}]}, SCOPE)
    assert [gt.grade(c.chunk_id, c.document_id, c.pages) for c in SCOPE] == [0, 0, 0, 2]
    assert gt.covered_units([SCOPE[3]]) == {("B", None)}


def test_chunk_level_takes_precedence_when_ids_exist():
    q = {
        "relevant_chunks": {"a1": 2, "zz": 1},
        "relevant": [{"document_id": "B", "pages": [1]}],
    }
    gt = resolve_ground_truth(q, SCOPE)
    assert gt.mode == "chunk" and gt.chunk_grades == {"a1": 2}
    assert gt.warnings and "not in this index" in gt.warnings[0]
    assert gt.grade("b1", "B", (1,)) == 0  # page labels are not mixed in


def test_chunk_ids_from_another_chunking_fall_back_to_pages_never_translated():
    q = {"relevant_chunks": {"other-chunking": 3}, "relevant": [{"document_id": "A", "pages": [1]}]}
    gt = resolve_ground_truth(q, SCOPE)
    assert gt.mode == "page" and "different chunking" in gt.warnings[0]
    only_chunks = resolve_ground_truth({"relevant_chunks": {"other-chunking": 3}}, SCOPE)
    assert only_chunks.mode is None and "different chunking" in only_chunks.reason


def test_no_usable_ground_truth_is_explained():
    assert resolve_ground_truth({}, SCOPE).reason == "no relevant documents/pages are labelled"
    outside = resolve_ground_truth({"relevant": [{"document_id": "C", "pages": [1]}]}, SCOPE)
    assert outside.mode is None and "in the evaluated index scope" in outside.reason
    no_chunk = resolve_ground_truth({"relevant": [{"document_id": "B", "pages": [7]}]}, SCOPE)
    assert no_chunk.mode is None and "no chunk" in no_chunk.reason


def test_partially_out_of_scope_labels_warn():
    q = {"relevant": [{"document_id": "A", "pages": [1]}, {"document_id": "C", "pages": [1]}]}
    gt = resolve_ground_truth(q, SCOPE)
    assert gt.mode == "page" and "not in the evaluated index scope" in gt.warnings[0]
