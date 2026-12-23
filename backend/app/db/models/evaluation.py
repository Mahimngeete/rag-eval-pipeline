"""Datasets, experiments, evaluation runs and per-question results.

Experiment = an immutable configuration snapshot. EvaluationRun = one execution of
an experiment (re-running creates a new run). EvaluationResult = one question in
one run, committed individually so partial failures never lose completed work.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, new_id, utcnow


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_format: Mapped[str | None] = mapped_column(String(16), nullable=True)  # json|csv|manual
    # Bumped on every change to the questions; content_hash identifies the exact question set.
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    content_hash: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, onupdate=utcnow
    )


class DatasetQuestion(Base):
    __tablename__ = "dataset_questions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), index=True
    )
    external_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    question: Mapped[str] = mapped_column(Text)
    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Page-level ground truth (chunking-independent):
    # [{"document_id": str, "pages": [int] (empty = whole document), "grade": int,
    #   "page_grades": {page: int}}]
    relevant: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # Optional chunk-level ground truth {chunk_id: grade}. Chunk ids depend on the chunking
    # configuration, so it only applies to indexes built with that chunking.
    relevant_chunks: Mapped[dict[str, int]] = mapped_column(JSON, default=dict, server_default="{}")
    difficulty: Mapped[str | None] = mapped_column(String(16), nullable=True)  # easy|medium|hard
    # answerable | out_of_scope | insufficient_evidence | conflicting
    question_type: Mapped[str] = mapped_column(
        String(24), default="answerable", server_default="answerable"
    )
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    answerable: Mapped[bool] = mapped_column(Boolean, default=True)  # derived from question_type
    position: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSON)  # full, resolved snapshot
    config_hash: Mapped[str] = mapped_column(String(32), index=True)
    mode: Mapped[str] = mapped_column(String(16), default="end_to_end", server_default="end_to_end")
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id"), index=True)
    dataset_version: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    dataset_hash: Mapped[str] = mapped_column(String(32), default="", server_default="")
    # Frozen copy of the questions: re-running always uses exactly these, whatever happens
    # to the dataset later.
    dataset_snapshot: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, server_default="[]"
    )
    document_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    index_id: Mapped[str | None] = mapped_column(ForeignKey("vector_indexes.id"), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="created", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE"), index=True
    )
    job_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    n_total: Mapped[int] = mapped_column(Integer, default=0)
    n_ok: Mapped[int] = mapped_column(Integer, default=0)
    n_failed: Mapped[int] = mapped_column(Integer, default=0)
    aggregate_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    environment: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # lib versions etc.
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    run_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True
    )
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), index=True)
    # Not a foreign key: results must survive edits/deletion of the live dataset question.
    question_id: Mapped[str] = mapped_column(String(36), index=True)
    question: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, server_default="{}")
    answer_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    citations: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, server_default="{}")
    failure_tags: Mapped[list[str]] = mapped_column(JSON, default=list, server_default="[]")
    # The pipeline trace (as in the Playground) minus candidate texts, for drill-down.
    trace: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, server_default="{}")
    rewritten_query: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Snapshot of exactly what was retrieved and passed to the generator.
    retrieved_chunks: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    generated_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieval_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    answer_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    judge_output: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    refusal: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    latency: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    token_usage: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    est_cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    execution_status: Mapped[str] = mapped_column(String(16), default="pending")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
