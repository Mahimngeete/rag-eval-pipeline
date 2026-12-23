"""Evaluation API: datasets, experiments, runs, comparisons and exports."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import (
    get_embedding_registry,
    get_job_runner,
    get_llm_registry,
    get_reranker_registry,
    get_vector_store,
)
from app.core.config import AppConfig, get_app_config
from app.core.errors import NotFoundError, ValidationFailedError
from app.db.models import Dataset, EvaluationResult, EvaluationRun, Experiment
from app.db.session import get_session
from app.schemas.evaluation import (
    ALL_JUDGE_METRICS,
    CompareRequest,
    DatasetCreate,
    DatasetDetail,
    DatasetSummary,
    DatasetUpdate,
    ExperimentCreate,
    ExperimentOut,
    ExperimentUpdate,
    ImportReport,
    QuestionIn,
    QuestionOut,
    RetrievalMatrixCreate,
)
from app.schemas.rag import RerankOverrides
from app.services.evaluation import datasets as ds_service
from app.services.evaluation.aggregate import FAILURE_TAGS
from app.services.experiments import service as exp_service
from app.services.experiments.compare import compare_runs
from app.services.experiments.reports import comparison_figure, results_csv, run_figure
from app.services.jobs.runner import JobRunner

router = APIRouter(tags=["evaluation"])


def eval_deps(
    request: Request,
    cfg: AppConfig = Depends(get_app_config),
) -> exp_service.EvalDeps:
    return exp_service.EvalDeps(
        store=get_vector_store(request),
        embeddings=get_embedding_registry(request),
        rerankers=get_reranker_registry(request),
        llms=get_llm_registry(request),
        app_config=cfg,
    )


# ----------------------------------------------------------------------------- options


@router.get("/evaluation/options")
def evaluation_options(request: Request, cfg: AppConfig = Depends(get_app_config)) -> dict:
    llms = get_llm_registry(request)
    ev = exp_service.evaluation_defaults(cfg)
    return {
        "judge_metrics": ALL_JUDGE_METRICS,
        "failure_tags": FAILURE_TAGS,
        "default_k_values": ev["k_values"],
        "default_judge_settings": {
            "temperature": ev["judge_temperature"],
            "max_tokens": ev["judge_max_tokens"],
        },
        "default_judge": cfg.models.defaults.get("judge"),
        "default_llm": cfg.models.defaults.get("llm"),
        "llm_providers": llms.status(),
        "question_types": ["answerable", "out_of_scope", "insufficient_evidence", "conflicting"],
        "difficulties": ["easy", "medium", "hard"],
    }


# ----------------------------------------------------------------------------- datasets


def _question_out(q: Any) -> QuestionOut:
    return QuestionOut.model_validate(
        {
            **ds_service.question_to_dict(q),
            "dataset_id": q.dataset_id,
            "created_at": q.created_at,
            "issues": ds_service.question_issues(q),
        }
    )


@router.get("/datasets", response_model=list[DatasetSummary])
def list_datasets(session: Session = Depends(get_session)) -> list[DatasetSummary]:
    rows = session.scalars(select(Dataset).order_by(Dataset.created_at.desc()))
    return [ds_service.summary(session, d) for d in rows]


@router.post("/datasets", response_model=DatasetSummary, status_code=201)
def create_dataset(req: DatasetCreate, session: Session = Depends(get_session)) -> DatasetSummary:
    ds = Dataset(name=req.name, description=req.description, source_format="manual", version=1)
    session.add(ds)
    session.flush()
    ds.content_hash = ds_service.compute_hash([])
    session.commit()
    return ds_service.summary(session, ds)


@router.get("/datasets/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str, session: Session = Depends(get_session)) -> DatasetDetail:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    return DatasetDetail(
        **ds_service.summary(session, ds).model_dump(),
        questions=[_question_out(q) for q in ds_service.questions_of(session, ds.id)],
    )


@router.patch("/datasets/{dataset_id}", response_model=DatasetSummary)
def update_dataset(
    dataset_id: str, req: DatasetUpdate, session: Session = Depends(get_session)
) -> DatasetSummary:
    """Name/description only: metadata does not change the question set or its version."""
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    for k, v in req.model_dump(exclude_unset=True).items():
        setattr(ds, k, v)
    session.commit()
    return ds_service.summary(session, ds)


@router.delete("/datasets/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str, session: Session = Depends(get_session)) -> Response:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    ds_service.delete_dataset(session, ds)
    session.commit()
    return Response(status_code=204)


@router.post("/datasets/{dataset_id}/questions", response_model=QuestionOut, status_code=201)
def add_question(
    dataset_id: str, req: QuestionIn, session: Session = Depends(get_session)
) -> QuestionOut:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    q = ds_service.add_question(session, ds, req)
    session.commit()
    return _question_out(q)


@router.put("/datasets/{dataset_id}/questions/{question_id}", response_model=QuestionOut)
def update_question(
    dataset_id: str, question_id: str, req: QuestionIn, session: Session = Depends(get_session)
) -> QuestionOut:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    q = ds_service.get_question_or_404(session, dataset_id, question_id)
    ds_service.update_question(session, ds, q, req)
    session.commit()
    return _question_out(q)


@router.delete("/datasets/{dataset_id}/questions/{question_id}", status_code=204)
def delete_question(
    dataset_id: str, question_id: str, session: Session = Depends(get_session)
) -> Response:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    q = ds_service.get_question_or_404(session, dataset_id, question_id)
    ds_service.delete_question(session, ds, q)
    session.commit()
    return Response(status_code=204)


@router.post("/datasets/{dataset_id}/import", response_model=ImportReport)
async def import_dataset(
    dataset_id: str,
    file: UploadFile = File(...),
    dry_run: bool = Query(False),
    session: Session = Depends(get_session),
) -> ImportReport:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    raw = await file.read(ds_service.MAX_IMPORT_BYTES + 1)
    report = ds_service.import_questions(
        session, ds, raw, file.filename or "upload", dry_run=dry_run
    )
    if dry_run:
        session.rollback()
    else:
        session.commit()
    report.dataset = ds_service.summary(session, ds)
    return report


@router.get("/datasets/{dataset_id}/export")
def export_dataset(dataset_id: str, session: Session = Depends(get_session)) -> Response:
    ds = ds_service.get_dataset_or_404(session, dataset_id)
    body = json.dumps(ds_service.export_questions(session, ds), ensure_ascii=False, indent=2)
    return Response(
        body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="dataset-{ds.id[:8]}.json"'},
    )


# ----------------------------------------------------------------------------- experiments


def _experiment_out(
    session: Session, exp: Experiment, *, reused: bool = False, warnings: list[str] | None = None
) -> dict[str, Any]:
    ds = session.get(Dataset, exp.dataset_id)
    runs = session.scalars(
        select(EvaluationRun)
        .where(EvaluationRun.experiment_id == exp.id)
        .order_by(EvaluationRun.created_at.desc())
    )
    out = ExperimentOut(
        id=exp.id,
        name=exp.name,
        description=exp.description,
        mode=exp.mode,
        config_hash=exp.config_hash,
        configuration=exp.configuration,
        dataset_id=exp.dataset_id,
        dataset_name=ds.name if ds else None,
        dataset_version=exp.dataset_version,
        dataset_hash=exp.dataset_hash,
        question_count=len(exp.dataset_snapshot or []),
        index_id=exp.index_id,
        document_ids=exp.document_ids or [],
        status=exp.status,
        created_at=exp.created_at,
        runs=[
            {**exp_service.run_summary(r, exp.configuration), "aggregate": r.aggregate_metrics}
            for r in runs
        ],
        reused=reused,
    ).model_dump()
    out["warnings"] = warnings or []
    return out


@router.get("/experiments")
def list_experiments(
    dataset_id: str | None = None, session: Session = Depends(get_session)
) -> list[dict[str, Any]]:
    stmt = select(Experiment).order_by(Experiment.created_at.desc())
    if dataset_id:
        stmt = stmt.where(Experiment.dataset_id == dataset_id)
    return [_experiment_out(session, e) for e in session.scalars(stmt)]


@router.post("/experiments", status_code=201)
def create_experiment(
    req: ExperimentCreate,
    response: Response,
    session: Session = Depends(get_session),
    deps: exp_service.EvalDeps = Depends(eval_deps),
) -> dict[str, Any]:
    """Create an immutable experiment. An identical configuration returns the existing one
    (200, ``reused=true``): the same configuration is never stored twice."""
    exp, reused, warnings = exp_service.create_experiment(session, deps, req)
    session.commit()
    if reused:
        response.status_code = 200
    return _experiment_out(session, exp, reused=reused, warnings=warnings)


@router.post("/experiments/retrieval-matrix", status_code=201)
def create_retrieval_matrix(
    req: RetrievalMatrixCreate,
    session: Session = Depends(get_session),
    deps: exp_service.EvalDeps = Depends(eval_deps),
) -> list[dict[str, Any]]:
    """One retrieval-only experiment per (method x reranking): identical questions, index and
    all other settings, so each pair differs in exactly one factor."""
    out = []
    for method in req.methods:
        for rerank in req.rerank:
            retrieval = req.retrieval.model_copy(deep=True)
            retrieval.method = method
            retrieval.rerank = (retrieval.rerank or RerankOverrides()).model_copy(
                update={"enabled": rerank}
            )
            label = f"{method}{' + rerank' if rerank else ''}"
            exp, reused, warnings = exp_service.create_experiment(
                session,
                deps,
                ExperimentCreate(
                    name=f"{req.name_prefix} · {label}",
                    dataset_id=req.dataset_id,
                    index_id=req.index_id,
                    mode="retrieval",
                    retrieval=retrieval,
                    k_values=req.k_values,
                ),
            )
            session.commit()
            out.append(_experiment_out(session, exp, reused=reused, warnings=warnings))
    return out


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, session: Session = Depends(get_session)) -> dict:
    exp = exp_service.get_experiment_or_404(session, experiment_id)
    out = _experiment_out(session, exp)
    out["dataset_snapshot"] = exp.dataset_snapshot
    return out


@router.patch("/experiments/{experiment_id}")
def update_experiment(
    experiment_id: str, req: ExperimentUpdate, session: Session = Depends(get_session)
) -> dict:
    exp = exp_service.get_experiment_or_404(session, experiment_id)
    for k, v in req.model_dump(exclude_unset=True).items():
        setattr(exp, k, v)
    session.commit()
    return _experiment_out(session, exp)


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: str, session: Session = Depends(get_session)) -> Response:
    exp = exp_service.get_experiment_or_404(session, experiment_id)
    exp_service.delete_experiment(session, exp)
    session.commit()
    return Response(status_code=204)


@router.post("/experiments/{experiment_id}/runs", status_code=202)
def start_run(
    experiment_id: str,
    session: Session = Depends(get_session),
    runner: JobRunner = Depends(get_job_runner),
    deps: exp_service.EvalDeps = Depends(eval_deps),
) -> dict[str, Any]:
    exp = exp_service.get_experiment_or_404(session, experiment_id)
    run = exp_service.start_run(session, runner, deps, exp)
    return exp_service.run_summary(run, exp.configuration)


# ----------------------------------------------------------------------------- runs


def _run_out(session: Session, run: EvaluationRun) -> dict[str, Any]:
    exp = session.get(Experiment, run.experiment_id)
    assert exp is not None
    return {
        **exp_service.run_summary(run, exp.configuration),
        "aggregate": run.aggregate_metrics,
        "environment": run.environment,
        "experiment": {
            "id": exp.id,
            "name": exp.name,
            "mode": exp.mode,
            "configuration": exp.configuration,
            "dataset_id": exp.dataset_id,
            "dataset_version": exp.dataset_version,
            "dataset_hash": exp.dataset_hash,
        },
    }


@router.get("/runs")
def list_runs(limit: int = Query(100, ge=1, le=500), session: Session = Depends(get_session)):
    runs = session.scalars(
        select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(limit)
    )
    return [_run_out(session, r) for r in runs]


@router.get("/runs/{run_id}")
def get_run(run_id: str, session: Session = Depends(get_session)) -> dict[str, Any]:
    return _run_out(session, exp_service.get_run_or_404(session, run_id))


def _run_results(session: Session, run_id: str) -> list[dict[str, Any]]:
    rows = session.scalars(
        select(EvaluationResult)
        .where(EvaluationResult.run_id == run_id)
        .order_by(EvaluationResult.created_at)
    )
    return [exp_service.result_dict(r) for r in rows]


@router.get("/runs/{run_id}/results")
def run_results(
    run_id: str,
    failure_tag: str | None = None,
    question_type: str | None = None,
    session: Session = Depends(get_session),
) -> list[dict[str, Any]]:
    """Question-level results (without chunk texts and traces; see the detail endpoint)."""
    exp_service.get_run_or_404(session, run_id)
    out = []
    for r in _run_results(session, run_id):
        if failure_tag and failure_tag not in r["failure_tags"]:
            continue
        if question_type and r["question"].get("question_type") != question_type:
            continue
        r = {**r, "trace": None}
        r["retrieved_chunks"] = [
            {k: v for k, v in c.items() if k != "text"} for c in r["retrieved_chunks"]
        ]
        out.append(r)
    return out


@router.get("/runs/{run_id}/results/{result_id}")
def run_result(run_id: str, result_id: str, session: Session = Depends(get_session)) -> dict:
    r = session.get(EvaluationResult, result_id)
    if r is None or r.run_id != run_id:
        raise NotFoundError("Result not found", code="result_not_found")
    return exp_service.result_dict(r)


@router.get("/runs/{run_id}/export.csv")
def export_run_csv(run_id: str, session: Session = Depends(get_session)) -> Response:
    run = exp_service.get_run_or_404(session, run_id)
    exp = session.get(Experiment, run.experiment_id)
    assert exp is not None
    body = results_csv(_run_results(session, run_id), exp.configuration["k_values"])
    return Response(
        body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="run-{run_id[:8]}.csv"'},
    )


@router.get("/runs/{run_id}/report.png")
def run_report(
    run_id: str, k: int | None = Query(None, ge=1), session: Session = Depends(get_session)
) -> Response:
    run = exp_service.get_run_or_404(session, run_id)
    if not run.aggregate_metrics:
        raise ValidationFailedError("The run has no results yet", code="run_not_finished")
    exp = session.get(Experiment, run.experiment_id)
    assert exp is not None
    ks = exp.configuration["k_values"]
    k = k if k in ks else max(ks)
    png = run_figure(exp.name, run.aggregate_metrics, _run_results(session, run_id), k)
    return Response(png, media_type="image/png")


# ----------------------------------------------------------------------------- compare


@router.post("/compare")
def compare(req: CompareRequest, session: Session = Depends(get_session)) -> dict[str, Any]:
    return compare_runs(
        session,
        req.run_ids,
        baseline_run_id=req.baseline_run_id,
        allow_unpaired=req.allow_unpaired,
    )


@router.get("/compare/report.png")
def compare_report(
    run_ids: list[str] = Query(..., min_length=2, max_length=8),
    metrics: list[str] = Query(default_factory=list),
    session: Session = Depends(get_session),
) -> Response:
    comparison = compare_runs(session, run_ids)
    k = _max_k(comparison)
    keys = metrics or [m for m in comparison["metrics"] if "@" not in m or m.endswith(f"@{k}")]
    return Response(comparison_figure(comparison, keys[:12]), media_type="image/png")


def _max_k(comparison: dict[str, Any]) -> int:
    sets = [set(r["configuration"]["k_values"]) for r in comparison["runs"]]
    common = set.intersection(*sets)
    return max(common or set.union(*sets))
