"""Per-question generation metrics and refusal classification.

Each metric is only computed where it is defined:

* answer-quality metrics (faithfulness, answer relevancy, answer correctness, citation
  accuracy) are *not applicable* to refusals: a refusal is measured by the refusal metrics;
* metrics that compare against a reference (context precision, context recall, answer
  correctness) are *missing_ground_truth* when the question has no expected answer;
* conflict handling only applies to questions labelled ``conflicting``.

Faithfulness (is the answer supported by the retrieved context?) and answer correctness
(does the answer agree with the human reference?) are separate metrics on purpose: an
answer can be faithful to a wrong passage, or correct while unsupported by the context.
"""

from __future__ import annotations

import re
from typing import Any

from app.schemas.evaluation import EXPECTS_REFUSAL
from app.services.evaluation.judge import Judge, Verdict, judge_inputs, skipped

REFUSAL_STATUSES = {"insufficient_context", "ungrounded"}
ANSWER_QUALITY = ("faithfulness", "answer_relevancy", "answer_correctness", "citation_accuracy")
_CITE = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITES = re.compile(r"((?:\[\d+\]\s*)+)(.*)", re.S)


def classify_refusal(question_type: str, answer_status: str) -> dict[str, Any]:
    refused = answer_status in REFUSAL_STATUSES
    expected = question_type in EXPECTS_REFUSAL
    if expected:
        outcome = "correct_refusal" if refused else "missed_refusal"
    else:
        outcome = "false_refusal" if refused else "answered"
    return {
        "refused": refused,
        # "model": the generator said it could not answer; "system": the pipeline withheld an
        # answer that cited no retrieved source (see services/rag/pipeline.py).
        "refused_by": None
        if not refused
        else ("model" if answer_status == "insufficient_context" else "system"),
        "expected_refusal": expected,
        "outcome": outcome,
    }


def citation_items(answer: str) -> list[dict[str, Any]]:
    """Sentences of the answer that carry ``[n]`` markers, with the numbers they cite."""
    sentences: list[str] = []
    for part in _SENTENCE.split(answer.strip()):
        # "... days. [1] Next" - citations after the full stop belong to the previous sentence.
        m = _LEADING_CITES.match(part)
        if m and sentences:
            sentences[-1] += " " + m.group(1).strip()
            part = m.group(2).strip()
        if part:
            sentences.append(part)
    items = []
    for sentence in sentences:
        cites = sorted({int(n) for n in _CITE.findall(sentence)})
        if cites:
            items.append({"id": len(items) + 1, "sentence": sentence.strip(), "cites": cites})
    return items


def evaluate_answer(
    judge: Judge | None,
    metrics: list[str],
    question: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Run every enabled judge metric for one question; returns ``{metric: verdict}``."""
    status = trace["status"]
    refused = status in REFUSAL_STATUSES
    answer = trace["answer"]
    reference = question.get("expected_answer")
    contexts = trace["context"]["sources"]
    qtext = question["question"]
    items = citation_items(answer) if not refused else []
    invalid_cites = len(trace["citations"]["invalid"])
    inputs = judge_inputs(qtext, answer, reference, contexts, items)
    out: dict[str, Verdict] = {}

    for m in metrics:
        if judge is None:
            out[m] = skipped(m, "not_evaluated", "no judge model configured for this experiment")
            continue
        if m == "conflict_handling" and question.get("question_type") != "conflicting":
            continue  # only reported for conflicting questions
        if refused and m in ANSWER_QUALITY:
            out[m] = skipped(m, "not_applicable", "the system refused to answer")
            continue
        if m in ("context_precision", "context_recall", "answer_correctness") and not reference:
            out[m] = skipped(m, "missing_ground_truth", "the question has no expected answer")
            continue
        if m in ("context_precision", "context_recall") and not contexts:
            # Nothing reached the generator: precision is undefined, recall is exactly 0.
            if m == "context_precision":
                out[m] = skipped(m, "not_applicable", "no context was retrieved")
            else:
                out[m] = Verdict(
                    m,
                    0.0,
                    "ok",
                    "no context was retrieved, so nothing is attributable",
                    deterministic=True,
                )
            continue
        if m == "citation_accuracy" and not items:
            if invalid_cites:
                out[m] = Verdict(
                    m,
                    0.0,
                    "ok",
                    "every citation pointed to a non-existent source",
                    details={"invalid_citations": invalid_cites},
                    deterministic=True,
                )
            else:
                out[m] = skipped(m, "not_applicable", "the answer contains no citations")
            continue
        if m == "conflict_handling" and refused:
            out[m] = Verdict(
                m,
                0.0,
                "ok",
                "the system refused instead of presenting the conflicting information",
                deterministic=True,
            )
            continue
        ctx = {
            "n_sources": len(contexts),
            "item_ids": [i["id"] for i in items],
            "invalid_citations": invalid_cites,
        }
        out[m] = judge.evaluate(m, inputs, ctx)
    return {m: v.as_dict() for m, v in out.items()}
