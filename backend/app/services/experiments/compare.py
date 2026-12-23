"""Comparing evaluation runs without misleading conclusions.

Rules enforced here:

1. **Same questions.** Runs are comparable only if their experiments froze the same dataset
   (equal ``dataset_hash``). Otherwise the comparison is refused unless explicitly forced, and
   even then no paired statistics are produced.
2. **Same corpus.** The document set (by content hash) must match; a different corpus is a
   different benchmark.
3. **Paired, on the common subset.** Each metric is compared only over questions that have a
   value in *every* run (a failed or unscorable question in one run is excluded everywhere),
   so averages are always over identical questions. ``n`` is reported per metric.
4. **Same judge for judge metrics.** LLM-judged metrics from different judge models or judge
   prompt versions are marked not comparable.
5. **Name the difference.** The configuration diff is computed and grouped into factors;
   when more than one factor differs the comparison is flagged as confounded (it cannot
   attribute the change to a single cause).

Uncertainty: per-metric paired differences vs the baseline come with a seeded bootstrap 95%
CI and win/tie/loss counts. A CI that includes 0 is reported as "no clear difference".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ConflictError, ValidationFailedError
from app.db.models import EvaluationResult, EvaluationRun, Experiment
from app.services.evaluation.aggregate import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    answer_values,
    retrieval_values,
)
from app.services.experiments.service import FINISHED_RUN, get_run_or_404, result_dict

# config key prefix -> factor name (first match wins)
FACTORS: list[tuple[str, str]] = [
    ("index.chunking", "chunking"),
    ("index.embedding", "embedding_model"),
    ("index.distance_metric", "embedding_model"),
    ("index.index_id", "index"),
    ("corpus", "corpus"),
    ("retrieval.method", "retrieval_method"),
    ("retrieval.rerank", "reranking"),
    ("retrieval.top_k", "top_k"),
    ("retrieval.document_ids", "corpus"),
    ("retrieval.", "retrieval_params"),
    ("generation.provider", "llm"),
    ("generation.model", "llm"),
    ("generation.params", "llm"),
    ("generation.", "generation_params"),
    ("prompt_versions.answer", "prompt"),
    ("prompt_versions.rewrite", "prompt"),
    ("prompt_versions.judge", "judge"),
    ("judge", "judge"),
    ("judge_metrics", "metric_settings"),
    ("k_values", "metric_settings"),
    ("mode", "mode"),
]
# Factors that do not change what the RAG system does (only how it is measured / named).
NON_CAUSAL = {"judge", "metric_settings", "index"}


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out |= flatten(v, f"{prefix}{k}.")
        return out
    return {prefix.rstrip("."): obj}


def factor_of(key: str) -> str:
    return next((f for p, f in FACTORS if key.startswith(p)), "other")


def config_diff(configs: list[dict[str, Any]]) -> dict[str, Any]:
    flats = [flatten(c) for c in configs]
    keys = sorted(set().union(*flats))
    differing = {}
    for k in keys:
        vals = [f.get(k) for f in flats]
        if any(v != vals[0] for v in vals[1:]):
            differing[k] = vals
    factors: dict[str, list[str]] = defaultdict(list)
    for k in differing:
        factors[factor_of(k)].append(k)
    causal = sorted(f for f in factors if f not in NON_CAUSAL)
    return {
        "keys": differing,
        "factors": dict(factors),
        "causal_factors": causal,
        "confounded": len(causal) > 1,
    }


def _judge_identity(cfg: dict[str, Any]) -> tuple:
    j = cfg.get("judge") or {}
    return (
        j.get("provider"),
        j.get("model"),
        j.get("temperature"),
        cfg["prompt_versions"].get("judge"),
    )


def paired_bootstrap(diffs: np.ndarray) -> list[float] | None:
    if len(diffs) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(diffs), size=(BOOTSTRAP_SAMPLES, len(diffs)))
    lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def _question_values(r: dict[str, Any]) -> dict[str, float]:
    vals = {f"retrieval.{k}": v for k, v in retrieval_values(r).items()}
    vals |= {f"answer.{k}": v for k, v in answer_values(r).items()}
    ref = r.get("refusal")
    if ref:
        vals["refusal.correct_behaviour"] = float(ref["outcome"] in ("answered", "correct_refusal"))
    return vals


def compare_runs(
    session: Session,
    run_ids: list[str],
    *,
    baseline_run_id: str | None = None,
    allow_unpaired: bool = False,
) -> dict[str, Any]:
    if len(set(run_ids)) != len(run_ids):
        raise ValidationFailedError("A run is listed twice", code="duplicate_runs")
    runs = [get_run_or_404(session, rid) for rid in run_ids]
    unfinished = [r.id for r in runs if r.status not in FINISHED_RUN]
    if unfinished:
        raise ConflictError(
            "Only finished runs can be compared",
            code="run_not_finished",
            details={"run_ids": unfinished},
        )
    exps = {
        e.id: e
        for e in session.scalars(
            select(Experiment).where(Experiment.id.in_({r.experiment_id for r in runs}))
        )
    }
    baseline = baseline_run_id or run_ids[0]
    if baseline not in run_ids:
        raise ValidationFailedError("The baseline must be one of the runs", code="invalid_baseline")

    issues: list[dict[str, str]] = []
    hashes = {exps[r.experiment_id].dataset_hash for r in runs}
    same_questions = len(hashes) == 1
    if not same_questions:
        issues.append(
            {
                "level": "error",
                "code": "different_datasets",
                "message": "The runs were evaluated on different question sets (dataset "
                "snapshots differ). Their scores are not comparable.",
            }
        )
        if not allow_unpaired:
            raise ConflictError(
                "These runs used different dataset snapshots; comparing their averages would "
                "be misleading",
                code="not_comparable",
                details={"issues": issues},
            )
    corpora = {
        tuple(sorted(d["sha256"] for d in exps[r.experiment_id].configuration["corpus"]))
        for r in runs
    }
    if len(corpora) > 1:
        issues.append(
            {
                "level": "error",
                "code": "different_corpus",
                "message": "The runs searched different document sets.",
            }
        )
    judges = {
        _judge_identity(exps[r.experiment_id].configuration)
        for r in runs
        if exps[r.experiment_id].configuration["mode"] == "end_to_end"
    }
    judge_comparable = len(judges) <= 1
    if not judge_comparable:
        issues.append(
            {
                "level": "warning",
                "code": "different_judges",
                "message": "Different judge models or judge prompts: LLM-judged metrics are not "
                "compared.",
            }
        )
    diff = config_diff([exps[r.experiment_id].configuration for r in runs])
    if diff["confounded"]:
        issues.append(
            {
                "level": "warning",
                "code": "confounded",
                "message": "More than one factor differs ("
                + ", ".join(diff["causal_factors"])
                + "): a difference cannot be attributed to a single cause.",
            }
        )
    if not diff["keys"]:
        issues.append(
            {
                "level": "info",
                "code": "same_configuration",
                "message": "Identical configurations: differences measure run-to-run variance "
                "(reproducibility).",
            }
        )

    # Per-question values, keyed by the question id of the frozen snapshot.
    per_run: dict[str, dict[str, dict[str, Any]]] = {}
    for r in runs:
        rows = session.scalars(select(EvaluationResult).where(EvaluationResult.run_id == r.id))
        per_run[r.id] = {x.question_id: result_dict(x) for x in rows}

    metric_keys = sorted(
        {k for rows in per_run.values() for res in rows.values() for k in _question_values(res)}
    )
    if not judge_comparable:
        metric_keys = [
            k
            for k in metric_keys
            if not (k.startswith("answer.") or k == "refusal.correct_behaviour")
        ]
    metrics: dict[str, Any] = {}
    if same_questions:
        for key in metric_keys:
            common = None
            for rid in run_ids:
                have = {
                    qid
                    for qid, res in per_run[rid].items()
                    if res["execution_status"] == "ok" and key in _question_values(res)
                }
                common = have if common is None else common & have
            qids = sorted(common or [])
            if not qids:
                continue
            vals = {
                rid: np.array([_question_values(per_run[rid][q])[key] for q in qids])
                for rid in run_ids
            }
            entry: dict[str, Any] = {
                "n": len(qids),
                "means": {rid: round(float(v.mean()), 6) for rid, v in vals.items()},
                "vs_baseline": {},
            }
            for rid in run_ids:
                if rid == baseline:
                    continue
                d = vals[rid] - vals[baseline]
                ci = paired_bootstrap(d)
                entry["vs_baseline"][rid] = {
                    "mean_diff": round(float(d.mean()), 6),
                    "ci95": ci,
                    "wins": int((d > 1e-9).sum()),
                    "losses": int((d < -1e-9).sum()),
                    "ties": int((np.abs(d) <= 1e-9).sum()),
                    "clear": bool(ci and (ci[0] > 0 or ci[1] < 0)),
                }
            metrics[key] = entry

    # Question-level table (all questions of the snapshot, union over runs).
    questions = []
    snapshot = exps[runs[0].experiment_id].dataset_snapshot if same_questions else []
    for q in snapshot:
        row = {
            "question_id": q["id"],
            "question": q["question"],
            "question_type": q.get("question_type"),
            "difficulty": q.get("difficulty"),
            "runs": {},
        }
        for rid in run_ids:
            res = per_run[rid].get(q["id"])
            if res is None:
                row["runs"][rid] = {"status": "not_run"}
                continue
            row["runs"][rid] = {
                "status": res["execution_status"],
                "values": _question_values(res),
                "failure_tags": res["failure_tags"],
                "answer_status": res["answer_status"],
                "result_id": res["id"],
            }
        questions.append(row)

    return {
        "baseline_run_id": baseline,
        "comparable": same_questions and len(corpora) == 1,
        "issues": issues,
        "runs": [
            {
                "run_id": r.id,
                "experiment_id": r.experiment_id,
                "experiment_name": exps[r.experiment_id].name,
                "mode": exps[r.experiment_id].mode,
                "status": r.status,
                "n_ok": r.n_ok,
                "n_failed": r.n_failed,
                "finished_at": r.finished_at,
                "configuration": exps[r.experiment_id].configuration,
                "aggregate": r.aggregate_metrics,
            }
            for r in runs
        ],
        "config_diff": diff,
        "metrics": metrics,
        "questions": questions,
    }


def latest_finished_run(session: Session, experiment_id: str) -> EvaluationRun | None:
    return session.scalar(
        select(EvaluationRun)
        .where(EvaluationRun.experiment_id == experiment_id, EvaluationRun.status.in_(FINISHED_RUN))
        .order_by(EvaluationRun.created_at.desc())
    )
