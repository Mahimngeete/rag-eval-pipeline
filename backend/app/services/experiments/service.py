"""Experiments: immutable configuration snapshots, and the evaluation runs that execute them.

An experiment freezes *everything* that determines its results:

* the fully resolved retrieval / generation / judge configuration (presets applied),
* the index identity (chunking + embedding configuration) and the exact document set,
  with each document's content hash,
* the dataset snapshot (questions + ground truth) and its content hash,
* the prompt versions and metric settings.

``config_hash`` is computed over all of that. Creating an experiment whose hash already
exists returns the existing experiment instead of a duplicate; any change produces a new
experiment. Experiments are never edited (only renamed), so a recorded result always
matches its configuration. Re-running an experiment adds a new run; earlier runs are kept,
which is also how run-to-run reproducibility is checked.
"""

from __future__ import annotations

import importlib.metadata as md
import platform
import time
from dataclasses import dataclass
from typing import Any

import structlog
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session, sessionmaker

from app import __version__
from app.core.config import AppConfig
from app.core.errors import AppError, ConflictError, NotFoundError, ValidationFailedError
from app.core.hashing import config_hash
from app.core.model_registry import ModelRegistry, split_ref
from app.core.secrets import redact
from app.db.base import utcnow
from app.db.models import (
    Chunk,
    ChunkingConfig,
    Dataset,
    Document,
    EmbeddingConfig,
    EvaluationResult,
    EvaluationRun,
    Experiment,
    IndexDocument,
    IndexStatus,
    JobStatus,
    VectorIndex,
)
from app.db.session import get_sessionmaker
from app.schemas.evaluation import ALL_JUDGE_METRICS, ExperimentCreate
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.evaluation import retrieval_metrics as rm
from app.services.evaluation.aggregate import aggregate
from app.services.evaluation.answer_metrics import classify_refusal, evaluate_answer
from app.services.evaluation.datasets import (
    compute_hash,
    get_dataset_or_404,
    question_to_dict,
    questions_of,
)
from app.services.evaluation.judge import JUDGE_PROMPT_VERSION, Judge
from app.services.evaluation.relevance import (
    ScopeChunk,
    ideal_grades,
    resolve_ground_truth,
)
from app.services.generation.base import LLMProvider
from app.services.jobs.runner import JobContext, JobRunner
from app.services.providers.provenance import provenance_of, run_provenance
from app.services.rag import prompts
from app.services.rag.pipeline import GenerationConfig, resolve_generation_config, run_rag
from app.services.retrieval.rerank import Reranker
from app.services.retrieval.service import (
    RetrievalConfig,
    get_index_or_404,
    resolve_retrieval_config,
    retrieve,
)
from app.services.vectorstore.chroma import VectorStore

log = structlog.get_logger(__name__)

ACTIVE_RUN = ("queued", "running")
FINISHED_RUN = ("completed", "completed_with_errors")
MAX_CONSECUTIVE_FAILURES = 5
# Errors that will repeat for every remaining question: stop instead of burning API quota.
FATAL_CODES = {
    "provider_auth_error",
    "model_not_found",
    "llm_provider_unavailable",
    "llm_model_unknown",
    "reranker_provider_unavailable",
    "reranker_model_unknown",
    "reranker_not_configured",
    "embedding_provider_unavailable",
    "embedding_model_unknown",
    "embedding_model_misconfigured",
    "index_empty",
    "documents_not_indexed",
}


@dataclass
class EvalDeps:
    store: VectorStore
    embeddings: EmbeddingRegistry
    rerankers: ModelRegistry[Reranker]
    llms: ModelRegistry[LLMProvider]
    app_config: AppConfig


# ----------------------------------------------------------------------------- lookups


def get_experiment_or_404(session: Session, experiment_id: str) -> Experiment:
    exp = session.get(Experiment, experiment_id)
    if exp is None:
        raise NotFoundError(f"Experiment {experiment_id} not found", code="experiment_not_found")
    return exp


def get_run_or_404(session: Session, run_id: str) -> EvaluationRun:
    run = session.get(EvaluationRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} not found", code="run_not_found")
    return run


def indexed_document_ids(session: Session, index_id: str) -> list[str]:
    return sorted(
        session.scalars(
            select(IndexDocument.document_id).where(
                IndexDocument.index_id == index_id, IndexDocument.status == IndexStatus.INDEXED
            )
        )
    )


def corpus_scope(session: Session, index: VectorIndex, document_ids: list[str]) -> list[ScopeChunk]:
    rows = session.execute(
        select(Chunk.id, Chunk.document_id, Chunk.pages)
        .where(
            Chunk.chunking_config_id == index.chunking_config_id,
            Chunk.document_id.in_(document_ids),
        )
        .order_by(Chunk.document_id, Chunk.chunk_index)
    )
    return [ScopeChunk(cid, did, tuple(pages or ())) for cid, did, pages in rows]


def _catalog_params(cfg: AppConfig, provider: str, model: str) -> dict[str, Any]:
    entry = next((e for e in cfg.models.llm if e.provider == provider and e.model == model), None)
    return dict(entry.params) if entry else {}


def _keep_nulls(r: Any) -> dict[str, Any]:
    sent = r.model_fields_set
    return {
        k: None
        for k in ("similarity_threshold", "document_ids")
        if k in sent and getattr(r, k) is None
    }


# ----------------------------------------------------------------------------- create


EVALUATION_FALLBACK: dict[str, Any] = {
    "k_values": [1, 3, 5, 10],
    "judge_temperature": 0.0,
    "judge_max_tokens": 2048,
}


def evaluation_defaults(cfg: AppConfig) -> dict[str, Any]:
    """Evaluation defaults: presets.yaml `evaluation` (+ Settings overrides) over fallbacks."""
    return {**EVALUATION_FALLBACK, **(cfg.presets.get("evaluation") or {})}


def build_configuration(
    session: Session, deps: EvalDeps, req: ExperimentCreate
) -> tuple[dict[str, Any], list[str]]:
    """Resolve and validate the full configuration snapshot. Returns (config, warnings)."""
    cfg = deps.app_config
    warnings: list[str] = []
    index = get_index_or_404(session, req.index_id)
    cc = session.get(ChunkingConfig, index.chunking_config_id)
    ec = session.get(EmbeddingConfig, index.embedding_config_id)
    assert cc is not None and ec is not None
    indexed = indexed_document_ids(session, index.id)
    overrides = req.retrieval.model_dump(exclude_none=True) | _keep_nulls(req.retrieval)
    scope = sorted(set(overrides.get("document_ids") or indexed))
    if not scope:
        raise ValidationFailedError(
            "The index has no indexed documents", code="index_empty", details={"index_id": index.id}
        )
    missing = sorted(set(scope) - set(indexed))
    if missing:
        raise ValidationFailedError(
            "Some selected documents are not indexed in this index",
            code="documents_not_indexed",
            details={"document_ids": missing},
        )
    # Freeze the document set explicitly: "all documents" would change as the index grows.
    overrides["document_ids"] = scope
    retrieval = resolve_retrieval_config(
        cfg.presets, overrides, cfg.models.defaults.get("reranker")
    )
    if retrieval.rerank.enabled and not deps.rerankers.is_known(
        retrieval.rerank.provider or "", retrieval.rerank.model or ""
    ):
        raise ValidationFailedError(
            f"Unknown reranker {retrieval.rerank.provider}/{retrieval.rerank.model}",
            code="reranker_model_unknown",
        )
    ev = evaluation_defaults(cfg)
    requested_ks = req.k_values or ev["k_values"]
    ks = [k for k in requested_ks if k <= retrieval.top_k]
    dropped = [k for k in requested_ks if k > retrieval.top_k]
    if dropped:
        warnings.append(
            f"k={dropped} exceed top_k={retrieval.top_k} and were dropped: metrics@k need k "
            "retrieved results"
        )
    if not ks:
        raise ValidationFailedError(
            f"Every k exceeds top_k={retrieval.top_k}", code="invalid_k_values"
        )

    generation: GenerationConfig | None = None
    judge: dict[str, Any] | None = None
    metrics: list[str] = []
    if req.mode == "retrieval":
        if req.generation or req.judge or req.judge_metrics:
            raise ValidationFailedError(
                "A retrieval-only experiment has no generation or judge settings",
                code="invalid_experiment",
            )
    else:
        generation = resolve_generation_config(
            cfg.presets,
            req.generation.model_dump(exclude_none=True) if req.generation else {},
            cfg.models.defaults.get("llm"),
        )
        if not deps.llms.is_known(generation.provider, generation.model):
            raise ValidationFailedError(
                f"Unknown LLM {generation.provider}/{generation.model}", code="llm_model_unknown"
            )
        if req.judge_metrics and not req.judge:
            raise ValidationFailedError("Judge metrics need a judge model", code="judge_required")
        if req.judge:
            j = req.judge
            if not deps.llms.is_known(j.provider, j.model):
                raise ValidationFailedError(
                    f"Unknown judge model {j.provider}/{j.model}", code="judge_model_unknown"
                )
            same = (j.provider, j.model) == (generation.provider, generation.model)
            if same and not j.allow_same_model:
                raise ValidationFailedError(
                    "The judge is the same model as the generator. Choose a different judge "
                    "model, or set allow_same_model to accept self-evaluation bias.",
                    code="judge_same_as_generator",
                )
            judge = {
                "provider": j.provider,
                "model": j.model,
                "temperature": ev["judge_temperature"] if j.temperature is None else j.temperature,
                "max_tokens": ev["judge_max_tokens"] if j.max_tokens is None else j.max_tokens,
                "params": _catalog_params(cfg, j.provider, j.model),
                "same_as_generator": same,
            }
            metrics = list(req.judge_metrics or ALL_JUDGE_METRICS)
        else:
            warnings.append(
                "No judge model: faithfulness, relevancy, context precision/recall, "
                "correctness and citation accuracy will not be evaluated"
            )

    docs = {d.id: d for d in session.scalars(select(Document).where(Document.id.in_(scope)))}
    configuration = {
        "mode": req.mode,
        "index": {
            "index_id": index.id,
            "distance_metric": index.distance_metric,
            "chunking_config_id": cc.id,
            "chunking_strategy": cc.strategy,
            "chunking_params": cc.params,
            "embedding_config_id": ec.id,
            "embedding_provider": ec.provider,
            "embedding_model": ec.model,
            "embedding_dimension": ec.dimension,
        },
        "corpus": [
            {"document_id": d, "filename": docs[d].filename, "sha256": docs[d].sha256}
            for d in scope
        ],
        "retrieval": retrieval.model_dump(),
        "generation": (
            {
                **generation.model_dump(),
                "params": _catalog_params(cfg, generation.provider, generation.model),
            }
            if generation
            else None
        ),
        "judge": judge,
        "judge_metrics": metrics,
        "k_values": ks,
        "prompt_versions": {
            "answer": prompts.PROMPT_VERSION if generation else None,
            "rewrite": prompts.REWRITE_PROMPT_VERSION if generation else None,
            "judge": JUDGE_PROMPT_VERSION if judge else None,
        },
    }
    return configuration, warnings


def create_experiment(
    session: Session, deps: EvalDeps, req: ExperimentCreate
) -> tuple[Experiment, bool, list[str]]:
    ds = get_dataset_or_404(session, req.dataset_id)
    qs = questions_of(session, ds.id)
    if not qs:
        raise ValidationFailedError(
            "The dataset has no questions", code="empty_dataset", details={"dataset_id": ds.id}
        )
    ds_hash = compute_hash(qs)
    if ds.content_hash != ds_hash:  # e.g. rows written by an older version: repair, don't guess
        ds.content_hash = ds_hash
    configuration, warnings = build_configuration(session, deps, req)
    h = config_hash({"configuration": configuration, "dataset_hash": ds_hash}, length=32)
    existing = session.scalar(select(Experiment).where(Experiment.config_hash == h))
    if existing is not None:
        return existing, True, warnings

    snapshot = [question_to_dict(q) for q in qs]
    scope_docs = {c["document_id"] for c in configuration["corpus"]}
    outside = sum(
        1
        for q in snapshot
        if q["relevant"] and not any(r["document_id"] in scope_docs for r in q["relevant"])
    )
    if outside:
        warnings.append(
            f"{outside} question(s) label only documents outside this index scope; their "
            "retrieval metrics will be reported as not scorable"
        )
    exp = Experiment(
        name=req.name,
        description=req.description,
        configuration=configuration,
        config_hash=h,
        mode=req.mode,
        dataset_id=ds.id,
        dataset_version=ds.version,
        dataset_hash=ds_hash,
        dataset_snapshot=snapshot,
        document_ids=sorted(scope_docs),
        index_id=req.index_id,
        prompt_version=configuration["prompt_versions"]["answer"],
        status="created",
    )
    session.add(exp)
    session.flush()
    return exp, False, warnings


def delete_experiment(session: Session, exp: Experiment) -> None:
    active = session.scalar(
        select(EvaluationRun.id).where(
            EvaluationRun.experiment_id == exp.id, EvaluationRun.status.in_(ACTIVE_RUN)
        )
    )
    if active:
        raise ConflictError("The experiment has a run in progress", code="run_in_progress")
    session.execute(delete(EvaluationResult).where(EvaluationResult.experiment_id == exp.id))
    session.execute(delete(EvaluationRun).where(EvaluationRun.experiment_id == exp.id))
    session.delete(exp)


# ----------------------------------------------------------------------------- runs


TRACKED_PACKAGES = (
    "chromadb",
    "fastembed",
    "sentence-transformers",
    "torch",
    "groq",
    "google-genai",
    "numpy",
)


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Installed versions (None = not installed); recorded with runs, shown in Settings."""
    pkgs: dict[str, str | None] = {}
    for name in names:
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    return pkgs


def environment(exp: Experiment) -> dict[str, Any]:
    pkgs = package_versions()
    return {
        "app_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "packages": pkgs,
        "config_hash": exp.config_hash,
        "dataset_hash": exp.dataset_hash,
    }


def check_corpus(session: Session, exp: Experiment) -> None:
    """The run must see exactly the corpus the experiment was defined on."""
    cfg = exp.configuration
    index = session.get(VectorIndex, cfg["index"]["index_id"])
    if index is None:
        raise ConflictError("The experiment's index no longer exists", code="corpus_changed")
    indexed = set(indexed_document_ids(session, index.id))
    changed = []
    for d in cfg["corpus"]:
        doc = session.get(Document, d["document_id"])
        if doc is None or doc.sha256 != d["sha256"] or d["document_id"] not in indexed:
            changed.append(d["filename"])
    if changed:
        raise ConflictError(
            "Documents of this experiment are no longer indexed (or changed), so a run would "
            "not reproduce it. Re-index them or create a new experiment.",
            code="corpus_changed",
            details={"documents": changed},
        )


def preflight(deps: EvalDeps, exp: Experiment) -> None:
    """Fail before queueing when a required model is unavailable (e.g. a missing API key)."""
    cfg = exp.configuration
    if cfg["generation"]:
        deps.llms.get(cfg["generation"]["provider"], cfg["generation"]["model"])
    if cfg["judge"]:
        deps.llms.get(cfg["judge"]["provider"], cfg["judge"]["model"])
    rr = cfg["retrieval"]["rerank"]
    if rr["enabled"]:
        deps.rerankers.get(rr["provider"], rr["model"])


def _instance(deps: EvalDeps, kind: str, provider: str, model: str) -> Any:
    registry = {"embedding": deps.embeddings, "reranker": deps.rerankers, "llm": deps.llms}[kind]
    return registry.get(provider, model)


def start_run(
    session: Session, runner: JobRunner, deps: EvalDeps, exp: Experiment
) -> EvaluationRun:
    active = session.scalar(
        select(EvaluationRun.id).where(
            EvaluationRun.experiment_id == exp.id, EvaluationRun.status.in_(ACTIVE_RUN)
        )
    )
    if active:
        raise ConflictError(
            "This experiment already has a run in progress",
            code="run_in_progress",
            details={"run_id": active},
        )
    check_corpus(session, exp)
    preflight(deps, exp)
    env = environment(exp)
    env["provenance"] = run_provenance(exp.configuration, lambda *ref: _instance(deps, *ref))
    run = EvaluationRun(
        experiment_id=exp.id,
        status="queued",
        n_total=len(exp.dataset_snapshot),
        environment=env,
    )
    session.add(run)
    exp.status = "queued"
    session.commit()
    run_id = run.id
    sf = get_sessionmaker()
    job_id = runner.submit(
        "evaluation",
        {"run_id": run_id, "experiment_id": exp.id},
        lambda ctx: execute_run(ctx, run_id, deps),
    )
    with sf() as s:
        s.execute(update(EvaluationRun).where(EvaluationRun.id == run_id).values(job_id=job_id))
        s.commit()
    session.expire_all()
    return session.get(EvaluationRun, run_id)  # type: ignore[return-value]


def _set_run(sf: sessionmaker[Session], run_id: str, **values: Any) -> None:
    with sf() as s:
        run = s.get(EvaluationRun, run_id)
        assert run is not None
        for k, v in values.items():
            setattr(run, k, v)
        exp = s.get(Experiment, run.experiment_id)
        if exp is not None and "status" in values:
            exp.status = values["status"]
        s.commit()


def execute_run(ctx: JobContext, run_id: str, deps: EvalDeps) -> dict[str, Any]:
    sf = ctx.session_factory
    try:
        return _execute(ctx, run_id, deps)
    except Exception as exc:
        msg = exc.message if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
        _set_run(sf, run_id, status="failed", error=redact(msg)[:2000], finished_at=utcnow())
        raise


def _execute(ctx: JobContext, run_id: str, deps: EvalDeps) -> dict[str, Any]:
    sf = ctx.session_factory
    with sf() as s:
        run = get_run_or_404(s, run_id)
        exp = get_experiment_or_404(s, run.experiment_id)
        exp_id, cfg, snapshot = exp.id, dict(exp.configuration), list(exp.dataset_snapshot)
        check_corpus(s, exp)
        index = s.get(VectorIndex, cfg["index"]["index_id"])
        assert index is not None
        scope = corpus_scope(s, index, [d["document_id"] for d in cfg["corpus"]])
    _set_run(sf, run_id, status="running", started_at=utcnow())

    retrieval = RetrievalConfig.model_validate(cfg["retrieval"])
    generation = (
        GenerationConfig.model_validate(
            {k: v for k, v in cfg["generation"].items() if k != "params"}
        )
        if cfg["generation"]
        else None
    )
    judge = None
    if cfg["judge"]:
        j = cfg["judge"]
        judge = Judge(
            deps.llms.get(j["provider"], j["model"]),
            temperature=j["temperature"],
            max_tokens=j["max_tokens"],
        )

    total = len(snapshot)
    ctx.progress(0, total)
    n_ok = n_failed = consecutive = 0
    abort: str | None = None
    for i, q in enumerate(snapshot):
        with sf() as s:
            res = evaluate_question(
                s, deps, cfg, q, scope, retrieval=retrieval, generation=generation, judge=judge
            )
            s.add(EvaluationResult(run_id=run_id, experiment_id=exp_id, question_id=q["id"], **res))
            s.commit()
        if res["execution_status"] == "ok":
            n_ok, consecutive = n_ok + 1, 0
        else:
            n_failed, consecutive = n_failed + 1, consecutive + 1
            code = (res.get("error") or "").split(":", 1)[0]
            if code in FATAL_CODES:
                abort = f"Stopped: '{code}' would fail every remaining question ({res['error']})"
            elif consecutive >= MAX_CONSECUTIVE_FAILURES:
                abort = f"Stopped after {consecutive} consecutive failures (last: {res['error']})"
        _set_run(sf, run_id, n_ok=n_ok, n_failed=n_failed)
        ctx.progress(i + 1, total)
        if abort:
            break

    with sf() as s:
        rows = [
            result_dict(r)
            for r in s.scalars(select(EvaluationResult).where(EvaluationResult.run_id == run_id))
        ]
    agg = aggregate(rows)
    agg["n_not_run"] = total - len(rows)
    if abort:
        status = "aborted"
    elif n_ok == 0:
        status = "failed"
    elif n_failed:
        status = "completed_with_errors"
    else:
        status = "completed"
    _set_run(
        sf,
        run_id,
        status=status,
        aggregate_metrics=agg,
        error=abort or (None if n_failed == 0 else f"{n_failed} question(s) failed"),
        finished_at=utcnow(),
    )
    log.info("evaluation_run_finished", run_id=run_id, status=status, ok=n_ok, failed=n_failed)
    job_status = {
        "completed": JobStatus.SUCCEEDED,
        "completed_with_errors": JobStatus.PARTIAL,
    }.get(status, JobStatus.FAILED)
    return {"_status": job_status, "run_id": run_id, "status": status}


# ----------------------------------------------------------------------------- one question


def _retrieved_rows(results: list[dict[str, Any]], grades: list[int], sources: list[dict]) -> list:
    in_ctx = {s["chunk_id"]: s["n"] for s in sources}
    keys = (
        "chunk_id",
        "document_id",
        "filename",
        "pages",
        "text",
        "retrieved_by",
        "dense_similarity",
        "dense_rank",
        "bm25_score",
        "bm25_rank",
        "rrf_score",
        "fused_rank",
        "rerank_score",
        "rerank_rank",
    )
    return [
        {
            "rank": i,
            **{k: r.get(k) for k in keys},
            "grade": g,
            "source_n": in_ctx.get(r["chunk_id"]),
        }
        for i, (r, g) in enumerate(zip(results, grades, strict=True), start=1)
    ]


def retrieval_evaluation(
    q: dict[str, Any], results: list[dict[str, Any]], scope: list[ScopeChunk], ks: list[int]
) -> tuple[dict[str, Any], list[int]]:
    gt = resolve_ground_truth(q, scope)
    retrieved = [ScopeChunk(r["chunk_id"], r["document_id"], tuple(r["pages"])) for r in results]
    grades = [gt.grade(c.chunk_id, c.document_id, c.pages) for c in retrieved]
    if gt.mode is None:
        reason = "out_of_scope" if q.get("question_type") == "out_of_scope" else gt.reason
        return {
            "ground_truth": None,
            "reason": reason,
            "warnings": gt.warnings,
            "values": {},
        }, grades
    ideal = ideal_grades(gt, scope)
    values = rm.compute_all(grades, ideal, ks)
    reachable = gt.covered_units(scope)
    unreachable = len(gt.evidence_units()) - len(reachable)
    warnings = list(gt.warnings)
    if unreachable:
        warnings.append(f"{unreachable} labelled page(s) have no chunk in this index (no text?)")
    for k in ks:
        covered = gt.covered_units(retrieved[:k]) & reachable
        values[f"evidence_recall@{k}"] = round(len(covered) / len(reachable), 6)
    first = next((i for i, g in enumerate(grades, start=1) if g > 0), None)
    return {
        "ground_truth": gt.mode,
        "reason": None,
        "warnings": warnings,
        "relevant_in_corpus": len(ideal),
        "evidence_units": len(reachable),
        "first_relevant_rank": first,
        "values": values,
    }, grades


def failure_tags(res: dict[str, Any], ks: list[int], dropped_relevant: bool) -> list[str]:
    if res["execution_status"] != "ok":
        return ["execution_error"]
    tags: list[str] = []
    rmx = res["retrieval_metrics"]
    vals = rmx.get("values") or {}
    kmax = max(ks)
    if vals:
        if vals.get(f"hit@{kmax}") == 0:
            tags.append("retrieval_miss")
        else:
            if (rmx.get("first_relevant_rank") or 1) > 1:
                tags.append("relevant_ranked_low")
            if vals.get(f"evidence_recall@{kmax}", 1) < 1:
                tags.append("partial_evidence")
    if dropped_relevant:
        tags.append("relevant_dropped_for_budget")
    am = res["answer_metrics"]

    def val(m: str) -> float | None:
        v = am.get(m) or {}
        return v.get("value") if v.get("status") == "ok" else None

    if (f := val("faithfulness")) is not None and f < 1:
        tags.append("unfaithful_answer")
    if (c := val("answer_correctness")) is not None and c < 0.5:
        tags.append("incorrect_answer")
    ca = val("citation_accuracy")
    if (res.get("citations") or {}).get("invalid") or (ca is not None and ca < 1):
        tags.append("invalid_citations")
    outcome = (res.get("refusal") or {}).get("outcome")
    if outcome in ("false_refusal", "missed_refusal"):
        tags.append(outcome)
    if (ch := val("conflict_handling")) is not None and ch < 1:
        tags.append("conflict_not_acknowledged")
    if any(v["status"] in ("judge_error", "judge_invalid_response") for v in am.values()):
        tags.append("judge_failed")
    return tags


def _cost(cfg: AppConfig, provider: str, model: str, usage: dict[str, Any]) -> float | None:
    price = cfg.price_for(provider, model)
    tin, tout = usage.get("input_tokens"), usage.get("output_tokens")
    if price is None or None in (price.input_per_million, price.output_per_million, tin, tout):
        return None
    return (tin * price.input_per_million + tout * price.output_per_million) / 1_000_000


def _compact_trace(trace: dict[str, Any]) -> dict[str, Any]:
    t = dict(trace)
    ret = dict(t.get("retrieval") or {})
    ret["results"] = [{k: v for k, v in c.items() if k != "text"} for c in ret.get("results", [])]
    ret["candidates"] = [
        {k: v for k, v in c.items() if k != "text"} for c in ret.get("candidates", [])
    ]
    t["retrieval"] = ret
    if "context" in t:
        ctx = dict(t["context"])
        ctx["sources"] = [{k: v for k, v in s.items() if k != "text"} for s in ctx["sources"]]
        t["context"] = ctx
    return t


def evaluate_question(
    session: Session,
    deps: EvalDeps,
    cfg: dict[str, Any],
    q: dict[str, Any],
    scope: list[ScopeChunk],
    *,
    retrieval: RetrievalConfig,
    generation: GenerationConfig | None,
    judge: Judge | None,
) -> dict[str, Any]:
    index_id = cfg["index"]["index_id"]
    base: dict[str, Any] = {
        "question": q,
        "reference_answer": q.get("expected_answer"),
        "retrieval_metrics": {},
        "answer_metrics": {},
        "retrieved_chunks": [],
        "latency": {},
        "token_usage": {},
    }
    t0 = time.perf_counter()
    try:
        if generation is None:
            r = retrieve(
                session,
                deps.store,
                deps.embeddings,
                deps.rerankers,
                index_id=index_id,
                query=q["question"],
                config=retrieval,
            ).as_dict()
            trace: dict[str, Any] = {
                "retrieval": r,
                "context": {"sources": [], "dropped_for_budget": []},
            }
            timings = {"retrieval": r["timings_ms"]["total"]}
        else:
            trace = run_rag(
                session,
                deps.store,
                deps.embeddings,
                deps.rerankers,
                deps.llms,
                index_id=index_id,
                question=q["question"],
                retrieval=retrieval,
                generation=generation,
            )
            timings = dict(trace["timings_ms"])
    except AppError as exc:
        return {
            **base,
            "execution_status": "failed",
            "error": redact(f"{exc.code}: {exc.message}")[:2000],
            "failure_tags": ["execution_error"],
        }
    except Exception as exc:  # noqa: BLE001 - one broken question must not end the run
        log.exception("evaluation_question_failed", question_id=q["id"])
        return {
            **base,
            "execution_status": "failed",
            "error": redact(f"internal_error: {type(exc).__name__}: {exc}")[:2000],
            "failure_tags": ["execution_error"],
        }
    timings.setdefault("total", round((time.perf_counter() - t0) * 1000, 1))

    results = trace["retrieval"]["results"]
    rmetrics, grades = retrieval_evaluation(q, results, scope, cfg["k_values"])
    sources = trace["context"]["sources"]
    dropped = set(trace["context"].get("dropped_for_budget") or [])
    dropped_relevant = any(
        g > 0 and r["chunk_id"] in dropped for r, g in zip(results, grades, strict=True)
    )
    res: dict[str, Any] = {
        **base,
        "execution_status": "ok",
        "error": None,
        "rewritten_query": trace.get("retrieval_query"),
        "retrieved_chunks": _retrieved_rows(results, grades, sources),
        "retrieval_metrics": rmetrics,
        "latency": timings,
    }
    if generation is not None:
        verdicts = evaluate_answer(judge, cfg["judge_metrics"], q, trace)
        judge_usage = [v.get("usage") or {} for v in verdicts.values() if not v["deterministic"]]

        def usage_sum(key: str) -> int | None:
            xs = [u.get(key) for u in judge_usage]
            return sum(xs) if all(x is not None for x in xs) else None

        usage = dict(trace["usage"])
        usage["judge_input_tokens"] = usage_sum("input_tokens")
        usage["judge_output_tokens"] = usage_sum("output_tokens")
        cost = _cost(deps.app_config, generation.provider, generation.model, trace["usage"])
        if cost is not None and judge is not None and judge_usage:
            jc = _cost(
                deps.app_config,
                cfg["judge"]["provider"],
                cfg["judge"]["model"],
                {
                    "input_tokens": usage["judge_input_tokens"],
                    "output_tokens": usage["judge_output_tokens"],
                },
            )
            cost = None if jc is None else cost + jc
        res.update(
            generated_answer=trace["answer"],
            answer_status=trace["status"],
            citations=trace["citations"],
            answer_metrics=verdicts,
            judge_output={
                "judge": f"{cfg['judge']['provider']}/{cfg['judge']['model']}"
                if cfg["judge"]
                else None,
                "prompt_version": JUDGE_PROMPT_VERSION if cfg["judge"] else None,
            },
            refusal=classify_refusal(q.get("question_type", "answerable"), trace["status"]),
            token_usage=usage,
            est_cost_usd=round(cost, 8) if cost is not None else None,
            trace=_compact_trace(trace),
        )
        if judge is not None:
            timings["judge"] = round(sum(v.get("latency_ms") or 0 for v in verdicts.values()), 1)
    else:
        res["trace"] = _compact_trace(trace)
    res["failure_tags"] = failure_tags(res, cfg["k_values"], dropped_relevant)
    return res


def result_dict(r: EvaluationResult) -> dict[str, Any]:
    return {
        "id": r.id,
        "run_id": r.run_id,
        "question_id": r.question_id,
        "question": r.question or {},
        "execution_status": r.execution_status,
        "error": r.error,
        "rewritten_query": r.rewritten_query,
        "retrieved_chunks": r.retrieved_chunks or [],
        "generated_answer": r.generated_answer,
        "reference_answer": r.reference_answer,
        "answer_status": r.answer_status,
        "citations": r.citations or {},
        "retrieval_metrics": r.retrieval_metrics or {},
        "answer_metrics": r.answer_metrics or {},
        "judge_output": r.judge_output,
        "refusal": r.refusal,
        "latency": r.latency or {},
        "token_usage": r.token_usage or {},
        "est_cost_usd": r.est_cost_usd,
        "failure_tags": r.failure_tags or [],
        "trace": r.trace or {},
    }


def mark_interrupted_runs(sf: sessionmaker[Session]) -> int:
    with sf() as s:
        runs = list(s.scalars(select(EvaluationRun).where(EvaluationRun.status.in_(ACTIVE_RUN))))
        for run in runs:
            run.status, run.error, run.finished_at = (
                "interrupted",
                "The server stopped before the run finished; completed questions are kept",
                utcnow(),
            )
            exp = s.get(Experiment, run.experiment_id)
            if exp is not None:
                exp.status = "interrupted"
        s.commit()
        return len(runs)


def run_summary(run: EvaluationRun, configuration: dict[str, Any]) -> dict[str, Any]:
    """``configuration`` is the run's experiment configuration (for provenance)."""
    return {
        "provenance": provenance_of(run.environment, configuration),
        "id": run.id,
        "experiment_id": run.experiment_id,
        "job_id": run.job_id,
        "status": run.status,
        "n_total": run.n_total,
        "n_ok": run.n_ok,
        "n_failed": run.n_failed,
        "error": run.error,
        "created_at": run.created_at,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
    }


def default_judge_ref(cfg: AppConfig) -> tuple[str, str] | None:
    return split_ref(cfg.models.defaults.get("judge"))


def dataset_of(session: Session, exp: Experiment) -> Dataset | None:
    return session.get(Dataset, exp.dataset_id)
