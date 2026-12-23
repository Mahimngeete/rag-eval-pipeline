"""Overview dashboard: totals and recent activity, computed from persisted data only.

Every run carries its provenance (real providers vs fakes/demonstration doubles) so the
dashboard never presents a fake judge's scores as model performance. The retrieval
strategy overview only puts runs side by side when they share dataset version, index and
every other setting except retrieval method / reranking (no misleading comparisons).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.base import as_utc
from app.db.models import (
    Chunk,
    Dataset,
    DatasetQuestion,
    Document,
    DocumentStatus,
    EvaluationRun,
    Experiment,
    IndexDocument,
    IndexStatus,
    VectorIndex,
)
from app.db.models.settings import ProviderActivity
from app.db.session import get_session
from app.services.experiments.compare import flatten
from app.services.providers.provenance import provenance_of

router = APIRouter(tags=["overview"])

FINISHED = ("completed", "completed_with_errors")
PROBLEM_RUNS = ("failed", "interrupted", "completed_with_errors")
RETRIEVAL_HEADLINE = ("hit", "mrr", "ndcg", "recall")
RECENT = 8


def _ts(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _metric(block: dict[str, Any], key: str) -> dict[str, Any] | None:
    m = (block or {}).get(key)
    return {"mean": m["mean"], "ci95": m.get("ci95"), "n": m["n"]} if m else None


def _headline(exp: Experiment, run: EvaluationRun) -> dict[str, Any]:
    agg = run.aggregate_metrics or {}
    k = max(exp.configuration.get("k_values") or [0])
    ret, ans = agg.get("retrieval") or {}, agg.get("answer") or {}
    out = {
        "k": k,
        "hit": _metric(ret, f"hit@{k}"),
        "ndcg": _metric(ret, f"ndcg@{k}"),
        "faithfulness": _metric(ans, "faithfulness"),
        "answer_correctness": _metric(ans, "answer_correctness"),
    }
    refusal = agg.get("refusal") or {}
    out["correct_refusal_rate"] = refusal.get("correct_refusal_rate")
    return out


def _run_item(exp: Experiment, run: EvaluationRun, datasets: dict[str, Dataset]) -> dict:
    ds = datasets.get(exp.dataset_id)
    return {
        "run_id": run.id,
        "experiment_id": exp.id,
        "experiment_name": exp.name,
        "mode": exp.mode,
        "status": run.status,
        "n_total": run.n_total,
        "n_ok": run.n_ok,
        "n_failed": run.n_failed,
        "dataset": {"id": exp.dataset_id, "name": ds.name if ds else None},
        "dataset_version": exp.dataset_version,
        "created_at": _ts(run.created_at),
        "finished_at": _ts(run.finished_at),
        "provenance": provenance_of(run.environment, exp.configuration),
        "headline": _headline(exp, run) if run.aggregate_metrics else None,
    }


def _variant(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    r = cfg["retrieval"]
    rr = r.get("rerank") or {}
    label = r["method"] + (" + rerank" if rr.get("enabled") else "")
    return label, {"method": r["method"], "rerank": bool(rr.get("enabled"))}


def _context_key(exp: Experiment) -> tuple:
    """Everything that must be equal for runs to be shown side by side: the full resolved
    configuration and dataset version, except the retrieval method and reranking on/off.
    (Reranker model / candidate count must match too, so differing rerank setups never
    share a group.)"""
    flat = flatten(exp.configuration)
    kept = {
        k: v for k, v in flat.items() if k not in ("retrieval.method", "retrieval.rerank.enabled")
    }
    return (exp.dataset_hash, repr(sorted(kept.items())))


def _retrieval_overview(pairs: list[tuple[Experiment, EvaluationRun]], datasets) -> dict | None:
    groups: dict[tuple, dict[str, tuple[Experiment, EvaluationRun]]] = {}
    for exp, run in pairs:  # newest first: the first run seen per variant is the latest
        if exp.mode != "retrieval" or run.status not in FINISHED or not run.aggregate_metrics:
            continue
        variants = groups.setdefault(_context_key(exp), {})
        label, _ = _variant(exp.configuration)
        variants.setdefault(label, (exp, run))
    if not groups:
        return None

    def rank(item: tuple[tuple, dict]) -> tuple:
        _, variants = item
        latest = max(r.finished_at or r.created_at for _, r in variants.values())
        return (len(variants), latest)

    _, variants = max(groups.items(), key=rank)
    exp0 = next(iter(variants.values()))[0]
    k = max(exp0.configuration["k_values"])
    ds = datasets.get(exp0.dataset_id)
    rows = []
    for label, (exp, run) in sorted(variants.items()):
        ret = (run.aggregate_metrics or {}).get("retrieval") or {}
        rows.append(
            {
                "label": label,
                **_variant(exp.configuration)[1],
                "run_id": run.id,
                "experiment_name": exp.name,
                "finished_at": _ts(run.finished_at),
                "provenance": provenance_of(run.environment, exp.configuration),
                "metrics": {m: _metric(ret, f"{m}@{k}") for m in RETRIEVAL_HEADLINE},
            }
        )
    idx = exp0.configuration.get("index") or {}
    return {
        "k": k,
        "dataset": {"id": exp0.dataset_id, "name": ds.name if ds else None},
        "dataset_version": exp0.dataset_version,
        "index": {
            "chunking": idx.get("chunking_strategy"),
            "embedding": f"{idx.get('embedding_provider')}/{idx.get('embedding_model')}",
        },
        "top_k": exp0.configuration["retrieval"]["top_k"],
        "variants": rows,
        "other_groups": len(groups) - 1,
    }


def _problems(session: Session, pairs, datasets) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for doc in session.scalars(
        select(Document)
        .where(Document.status.in_([DocumentStatus.FAILED, DocumentStatus.PROCESSED_WITH_WARNINGS]))
        .order_by(Document.uploaded_at.desc())
        .limit(RECENT)
    ):
        warnings = (doc.metadata_ or {}).get("warnings") or []
        failed = doc.status == DocumentStatus.FAILED
        items.append(
            {
                "kind": "document",
                "level": "error" if failed else "warning",
                "title": doc.original_filename,
                "detail": (doc.error or "Processing failed")
                if failed
                else f"{len(warnings)} warning(s): "
                + "; ".join(str(w.get("message", w.get("code", ""))) for w in warnings[:2]),
                "at": _ts(doc.processed_at or doc.uploaded_at),
                "link": f"/documents/{doc.id}",
            }
        )
    for exp, run in pairs:
        if run.status in PROBLEM_RUNS and len([i for i in items if i["kind"] == "run"]) < RECENT:
            items.append(
                {
                    "kind": "run",
                    "level": "warning" if run.status == "completed_with_errors" else "error",
                    "title": exp.name,
                    "detail": run.error
                    or (
                        f"{run.n_failed} of {run.n_total} questions failed"
                        if run.n_failed
                        else run.status.replace("_", " ")
                    ),
                    "at": _ts(run.finished_at or run.created_at),
                    "link": f"/analytics?runs={run.id}",
                }
            )
    for row, filename in session.execute(
        select(IndexDocument, Document.original_filename)
        .join(Document, Document.id == IndexDocument.document_id)
        .where(IndexDocument.status == IndexStatus.FAILED)
        .order_by(IndexDocument.updated_at.desc())
        .limit(RECENT)
    ):
        items.append(
            {
                "kind": "indexing",
                "level": "error",
                "title": filename,
                "detail": row.error or "Indexing failed",
                "at": _ts(row.updated_at),
                "link": f"/documents/{row.document_id}",
            }
        )
    for act in session.scalars(
        select(ProviderActivity)
        .where(ProviderActivity.last_error_at.is_not(None))
        .order_by(ProviderActivity.last_error_at.desc())
        .limit(RECENT)
    ):
        if act.last_success_at and as_utc(act.last_success_at) > as_utc(act.last_error_at):
            continue  # recovered since
        target = act.provider + (f"/{act.model}" if act.model else "")
        items.append(
            {
                "kind": "provider",
                "level": "error",
                "title": f"{target} ({act.kind})",
                "detail": f"{act.last_error_code}: {act.last_error_message}",
                "at": _ts(act.last_error_at),
                "link": "/settings",
            }
        )
    items.sort(key=lambda i: i["at"] or "", reverse=True)
    return items[:12]


@router.get("/overview")
def overview(session: Session = Depends(get_session)) -> dict[str, Any]:
    by_status = Counter(
        dict(session.execute(select(Document.status, func.count()).group_by(Document.status)).all())
    )
    indexed = session.execute(
        select(func.count(), func.coalesce(func.sum(IndexDocument.chunk_count), 0)).where(
            IndexDocument.status == IndexStatus.INDEXED
        )
    ).one()
    datasets = {d.id: d for d in session.scalars(select(Dataset))}
    pairs = list(
        session.execute(
            select(Experiment, EvaluationRun)
            .join(EvaluationRun, EvaluationRun.experiment_id == Experiment.id)
            .order_by(EvaluationRun.created_at.desc())
        ).all()
    )
    runs = [_run_item(e, r, datasets) for e, r in pairs]
    finished = [r for r in runs if r["status"] in FINISHED]
    run_status = Counter(r["status"] for r in runs)
    modes = Counter(
        session.scalars(select(Experiment.mode)).all()  # experiments without runs count too
    )
    return {
        "documents": {
            "total": sum(by_status.values()),
            "processed": by_status.get(DocumentStatus.PROCESSED, 0),
            "with_warnings": by_status.get(DocumentStatus.PROCESSED_WITH_WARNINGS, 0),
            "failed": by_status.get(DocumentStatus.FAILED, 0),
            "in_progress": by_status.get(DocumentStatus.UPLOADED, 0)
            + by_status.get(DocumentStatus.PROCESSING, 0),
        },
        "indexing": {
            "indexes": session.scalar(select(func.count()).select_from(VectorIndex)) or 0,
            "indexed_documents": indexed[0],
            "indexed_chunks": int(indexed[1]),
            "stored_chunks": session.scalar(select(func.count()).select_from(Chunk)) or 0,
        },
        "evaluation": {
            "datasets": len(datasets),
            "questions": session.scalar(select(func.count()).select_from(DatasetQuestion)) or 0,
            "experiments": sum(modes.values()),
            "experiments_by_mode": dict(modes),
            "runs": len(runs),
            "runs_by_status": dict(run_status),
            "finished_runs": len(finished),
            "finished_real_runs": sum(1 for r in finished if r["provenance"]["real"]),
        },
        "recent_runs": runs[:RECENT],
        "latest_results": finished[:5],
        "retrieval_overview": _retrieval_overview(pairs, datasets),
        "problems": _problems(session, pairs, datasets),
    }
