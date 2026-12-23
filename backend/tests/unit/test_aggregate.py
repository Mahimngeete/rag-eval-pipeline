"""Aggregation, uncertainty, refusal rates and configuration diffs (no database)."""

from __future__ import annotations

import pytest

from app.services.evaluation.aggregate import aggregate, bootstrap_ci, refusal_summary, summarise
from app.services.experiments.compare import config_diff, flatten


def res(
    qtype="answerable",
    outcome="answered",
    refused=False,
    faith=None,
    rv=None,  # noqa: ANN001, ANN201
    status="ok",
    difficulty="easy",
    tags=(),
    reason=None,
):
    expected = qtype in ("out_of_scope", "insufficient_evidence")
    am = {} if faith is None else {"faithfulness": {"value": faith, "status": "ok"}}
    return {
        "execution_status": status,
        "question": {"question_type": qtype, "difficulty": difficulty},
        "refusal": {"outcome": outcome, "refused": refused, "expected_refusal": expected},
        "retrieval_metrics": {"values": rv or {}, "reason": reason},
        "answer_metrics": am,
        "latency": {"total": 100.0},
        "token_usage": {"input_tokens": 10, "output_tokens": 2},
        "est_cost_usd": None,
        "failure_tags": list(tags),
    }


def test_summary_reports_n_and_a_deterministic_ci():
    s = summarise([0.0, 1.0, 1.0, 1.0])
    assert s["mean"] == 0.75 and s["n"] == 4
    assert s["ci95"] == bootstrap_ci([0.0, 1.0, 1.0, 1.0])  # seeded: same input, same CI
    assert 0.0 <= s["ci95"][0] <= 0.75 <= s["ci95"][1] <= 1.0
    assert summarise([0.5]) == {"mean": 0.5, "n": 1, "ci95": None, "std": None}
    assert summarise([])["mean"] is None


def test_refusal_rates_hand_counted():
    rows = [
        res(outcome="answered", faith=1.0),
        res(outcome="answered", faith=0.5),  # unsupported claim
        res(outcome="false_refusal", refused=True),
        res("out_of_scope", "correct_refusal", refused=True),
        res("out_of_scope", "missed_refusal", faith=0.0),
        res("insufficient_evidence", "correct_refusal", refused=True),
    ]
    s = refusal_summary(rows)
    assert s["n_should_answer"] == 3 and s["n_should_refuse"] == 3
    assert s["answer_rate"] == pytest.approx(2 / 3)
    assert s["false_refusal_rate"] == pytest.approx(1 / 3)
    assert s["correct_refusal_rate"] == pytest.approx(2 / 3)  # recall of refusals
    assert s["missed_refusal_rate"] == pytest.approx(1 / 3)
    assert s["refusal_precision"] == pytest.approx(2 / 3)  # 2 of 3 refusals were right
    assert s["refusal_f1"] == pytest.approx(2 / 3)
    assert s["by_type"]["out_of_scope"] == {"n": 2, "correct_refusal_rate": 0.5}
    # answered: faith 1.0, 0.5 and the missed refusal (0.0) -> 2 of 3 have unsupported claims
    assert s["unsupported_answer_rate"] == pytest.approx(2 / 3) and s["n_answered_judged"] == 3


def test_refusal_rates_undefined_rather_than_zero():
    s = refusal_summary([res(outcome="answered")])
    assert s["correct_refusal_rate"] is None and s["refusal_f1"] is None
    never = refusal_summary([res("out_of_scope", "missed_refusal")])
    assert never["refusal_precision"] is None and never["refusal_f1"] == 0.0


def test_aggregate_excludes_failed_and_unscorable_questions_and_counts_them():
    rows = [
        res(rv={"hit@5": 1.0}),
        res(rv={"hit@5": 0.0}, tags=["retrieval_miss"]),
        res("out_of_scope", "correct_refusal", refused=True, reason="out_of_scope"),
        res(status="failed", tags=["execution_error"]),
    ]
    agg = aggregate(rows)
    assert agg["n_ok"] == 3 and agg["n_failed"] == 1
    assert agg["retrieval"]["hit@5"]["mean"] == 0.5 and agg["retrieval"]["hit@5"]["n"] == 2
    assert agg["retrieval_excluded"] == {"out_of_scope": 1}
    assert agg["failure_tags"] == {"execution_error": 1, "retrieval_miss": 1}
    assert agg["by_question_type"]["answerable"]["n"] == 2
    assert agg["tokens"] == {"input": 30, "output": 6, "judge_input": None}
    assert agg["est_cost_usd"] is None  # no pricing configured: unknown, not 0


def test_config_diff_names_factors_and_flags_confounding():
    base = {
        "index": {"chunking_strategy": "fixed", "embedding_model": "m1"},
        "retrieval": {"method": "dense", "top_k": 5, "rerank": {"enabled": False}},
        "judge": None,
        "k_values": [5],
    }
    one = {**base, "retrieval": {**base["retrieval"], "method": "bm25"}}
    d = config_diff([base, one])
    assert d["keys"] == {"retrieval.method": ["dense", "bm25"]}
    assert d["causal_factors"] == ["retrieval_method"] and not d["confounded"]

    two = {**one, "index": {**base["index"], "chunking_strategy": "semantic"}}
    d2 = config_diff([base, two])
    assert d2["causal_factors"] == ["chunking", "retrieval_method"] and d2["confounded"]

    measured_only = {**base, "k_values": [1, 5]}
    assert not config_diff([base, measured_only])["confounded"]
    assert flatten({"a": {"b": 1}, "c": [1]}) == {"a.b": 1, "c": [1]}
