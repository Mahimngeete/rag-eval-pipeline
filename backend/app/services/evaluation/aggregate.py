"""Run-level aggregation of per-question results, with uncertainty and failure accounting.

Principles:
* a mean is always reported with ``n`` (how many questions it is over) and the number of
  questions excluded per reason - never a bare number;
* 95% confidence intervals use a seeded percentile bootstrap (deterministic: the same
  results always give the same interval);
* nothing that was not measured is imputed: unscorable questions are excluded and counted.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 20261223

# Failure tags, in the order the UI lists them.
FAILURE_TAGS = {
    "execution_error": "The question could not be run (provider or pipeline error)",
    "retrieval_miss": "No relevant chunk in the final top-k",
    "relevant_ranked_low": "The first relevant chunk is not ranked first",
    "partial_evidence": "Some labelled evidence (pages) was not retrieved",
    "relevant_dropped_for_budget": "A relevant chunk was retrieved but left out of the context",
    "unfaithful_answer": "The answer contains claims the context does not support",
    "incorrect_answer": "Answer correctness below 0.5 against the reference",
    "invalid_citations": "Citations pointing to non-existent or non-supporting sources",
    "false_refusal": "Refused an answerable question",
    "missed_refusal": "Answered a question that should have been refused",
    "conflict_not_acknowledged": "Did not acknowledge conflicting sources",
    "judge_failed": "At least one judge metric could not be scored",
}


def bootstrap_ci(values: Sequence[float], *, seed: int = BOOTSTRAP_SEED) -> list[float] | None:
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(BOOTSTRAP_SAMPLES, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def summarise(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "n": 0, "ci95": None, "std": None}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 6),
        "n": len(values),
        "ci95": bootstrap_ci(values),
        "std": round(float(arr.std(ddof=1)), 6) if len(values) > 1 else None,
    }


def percentile(values: Sequence[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None


def retrieval_values(result: dict[str, Any]) -> dict[str, float]:
    rm = result.get("retrieval_metrics") or {}
    return rm.get("values") or {}


def answer_values(result: dict[str, Any]) -> dict[str, float]:
    return {
        m: v["value"]
        for m, v in (result.get("answer_metrics") or {}).items()
        if v.get("status") == "ok" and v.get("value") is not None
    }


def _mean_block(results: Iterable[dict[str, Any]], getter) -> dict[str, Any]:  # noqa: ANN001
    per_metric: dict[str, list[float]] = defaultdict(list)
    for r in results:
        for k, v in getter(r).items():
            per_metric[k].append(v)
    return {k: summarise(v) for k, v in sorted(per_metric.items())}


def refusal_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in results if r.get("refusal")]
    outcomes = Counter(r["refusal"]["outcome"] for r in rows)
    should = [r for r in rows if r["refusal"]["expected_refusal"]]
    should_not = [r for r in rows if not r["refusal"]["expected_refusal"]]
    refused = [r for r in rows if r["refusal"]["refused"]]

    def rate(num: int, den: int) -> float | None:
        return round(num / den, 6) if den else None

    correct = outcomes["correct_refusal"]
    precision = rate(correct, len(refused))
    recall = rate(correct, len(should))
    if recall is None:  # nothing should have been refused: F1 is undefined
        f1 = None
    elif not precision or not recall:  # includes "never refused" (precision undefined)
        f1 = 0.0
    else:
        f1 = round(2 * precision * recall / (precision + recall), 6)
    by_type: dict[str, dict[str, Any]] = {}
    for qt in ("out_of_scope", "insufficient_evidence"):
        sub = [r for r in should if r["question"].get("question_type") == qt]
        ok = sum(1 for r in sub if r["refusal"]["outcome"] == "correct_refusal")
        by_type[qt] = {"n": len(sub), "correct_refusal_rate": rate(ok, len(sub))}
    answered = [r for r in rows if not r["refusal"]["refused"]]
    faith = [answer_values(r).get("faithfulness") for r in answered]
    faith = [f for f in faith if f is not None]
    conflict = [
        answer_values(r).get("conflict_handling")
        for r in rows
        if r["question"].get("question_type") == "conflicting"
    ]
    conflict = [c for c in conflict if c is not None]
    return {
        "outcomes": dict(outcomes),
        "n_should_answer": len(should_not),
        "n_should_refuse": len(should),
        "answer_rate": rate(outcomes["answered"], len(should_not)),
        "false_refusal_rate": rate(outcomes["false_refusal"], len(should_not)),
        "correct_refusal_rate": recall,
        "missed_refusal_rate": rate(outcomes["missed_refusal"], len(should)),
        "refusal_precision": precision,
        "refusal_f1": f1,
        "by_type": by_type,
        # Of answered questions whose faithfulness was judged: share with >= 1 unsupported claim.
        "unsupported_answer_rate": rate(sum(1 for f in faith if f < 1.0), len(faith)),
        "n_answered_judged": len(faith),
        "conflict_acknowledged_rate": rate(sum(1 for c in conflict if c >= 1.0), len(conflict)),
        "n_conflicting_judged": len(conflict),
    }


def aggregate(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in results if r["execution_status"] == "ok"]
    gt_excluded = Counter(
        (r.get("retrieval_metrics") or {}).get("reason") or "unknown"
        for r in ok
        if not retrieval_values(r)
    )
    answer_status: dict[str, Counter] = defaultdict(Counter)
    for r in ok:
        for m, v in (r.get("answer_metrics") or {}).items():
            answer_status[m][v["status"]] += 1

    def breakdown(key: str) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in ok:
            groups[r["question"].get(key) or "unset"].append(r)
        return {
            g: {
                "n": len(rs),
                "retrieval": _mean_block(rs, retrieval_values),
                "answer": _mean_block(rs, answer_values),
            }
            for g, rs in sorted(groups.items())
        }

    total_ms = [r["latency"].get("total") for r in ok if r["latency"].get("total") is not None]
    gen_ms = [r["latency"].get("generation") for r in ok if r["latency"].get("generation")]
    ret_ms = [
        r["latency"].get("retrieval") for r in ok if r["latency"].get("retrieval") is not None
    ]
    tok_in = [r["token_usage"].get("input_tokens") for r in ok]
    tok_out = [r["token_usage"].get("output_tokens") for r in ok]
    judge_in = [r["token_usage"].get("judge_input_tokens") for r in ok]
    costs = [r.get("est_cost_usd") for r in ok]
    tags = Counter(t for r in results for t in r.get("failure_tags") or [])

    def total(xs: list[Any]) -> int | None:
        return sum(xs) if xs and all(x is not None for x in xs) else None

    return {
        "n_questions": len(results),
        "n_ok": len(ok),
        "n_failed": len(results) - len(ok),
        "retrieval": _mean_block(ok, retrieval_values),
        "retrieval_excluded": dict(gt_excluded),
        "answer": _mean_block(ok, answer_values),
        "answer_status": {m: dict(c) for m, c in sorted(answer_status.items())},
        "refusal": refusal_summary(ok),
        "by_difficulty": breakdown("difficulty"),
        "by_question_type": breakdown("question_type"),
        "latency_ms": {
            "total_p50": percentile(total_ms, 50),
            "total_p95": percentile(total_ms, 95),
            "retrieval_p50": percentile(ret_ms, 50),
            "generation_p50": percentile(gen_ms, 50),
        },
        "tokens": {
            # None (not 0) when the provider did not report usage for some question.
            "input": total(tok_in),
            "output": total(tok_out),
            "judge_input": total(judge_in),
        },
        "est_cost_usd": round(sum(costs), 6)
        if costs and all(c is not None for c in costs)
        else None,
        "failure_tags": {t: tags[t] for t in FAILURE_TAGS if tags[t]},
    }
