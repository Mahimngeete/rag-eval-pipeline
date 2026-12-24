"""API schemas for evaluation datasets, experiments, runs and comparisons."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.rag import GenerationOverrides, RetrievalOverrides

Difficulty = Literal["easy", "medium", "hard"]
QuestionType = Literal["answerable", "out_of_scope", "insufficient_evidence", "conflicting"]
EXPECTS_REFUSAL = ("out_of_scope", "insufficient_evidence")


def require_name(v: str | None) -> str:
    """Leaving ``name`` out of an update keeps it; sending null is an error, not a rename."""
    if v is None:
        raise ValueError("name cannot be null")
    return v


class RelevantRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=64)
    pages: list[int] = Field(default_factory=list, description="1-based; empty = whole document")
    grade: int = Field(default=1, ge=1, le=3, description="graded relevance 1 (partial) - 3")
    page_grades: dict[int, int] = Field(default_factory=dict)

    @field_validator("pages")
    @classmethod
    def _pages(cls, v: list[int]) -> list[int]:
        if any(p < 1 for p in v):
            raise ValueError("pages are 1-based")
        return sorted(set(v))

    @field_validator("page_grades")
    @classmethod
    def _page_grades(cls, v: dict[int, int]) -> dict[int, int]:
        for p, g in v.items():
            if p < 1 or not 0 <= g <= 3:
                raise ValueError("page_grades maps 1-based pages to grades 0-3")
        return v


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    external_id: str | None = Field(default=None, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    expected_answer: str | None = Field(default=None, max_length=20000)
    relevant: list[RelevantRef] = Field(default_factory=list)
    relevant_chunks: dict[str, int] = Field(default_factory=dict)
    difficulty: Difficulty | None = None
    question_type: QuestionType = "answerable"
    category: str | None = Field(default=None, max_length=64)

    @field_validator("expected_answer", "external_id", "category")
    @classmethod
    def _blank_is_none(cls, v: str | None) -> str | None:
        return v or None

    @field_validator("relevant_chunks")
    @classmethod
    def _chunk_grades(cls, v: dict[str, int]) -> dict[str, int]:
        for cid, g in v.items():
            if not cid or not 1 <= g <= 3:
                raise ValueError("relevant_chunks maps chunk ids to grades 1-3")
        return v

    @model_validator(mode="after")
    def _type_rules(self) -> QuestionIn:
        if self.question_type == "out_of_scope" and (self.relevant or self.relevant_chunks):
            raise ValueError(
                "an out_of_scope question cannot have relevant documents; use "
                "insufficient_evidence when related but insufficient material exists"
            )
        return self


class QuestionOut(QuestionIn):
    model_config = ConfigDict(extra="ignore", from_attributes=True)

    id: str
    dataset_id: str
    position: int
    answerable: bool
    issues: list[str] = Field(default_factory=list)
    created_at: datetime


class DatasetCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)


class DatasetUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)

    @field_validator("name")
    @classmethod
    def _name_not_null(cls, v: str | None) -> str:
        return require_name(v)


class DatasetSummary(BaseModel):
    id: str
    name: str
    description: str | None
    source_format: str | None
    version: int
    content_hash: str | None
    created_at: datetime
    updated_at: datetime | None
    stats: dict[str, Any]
    experiment_count: int


class DatasetDetail(DatasetSummary):
    questions: list[QuestionOut]


class ImportRowError(BaseModel):
    row: int
    external_id: str | None = None
    question: str | None = None
    errors: list[str]


class ImportReport(BaseModel):
    dry_run: bool
    format: str
    rows: int
    imported: int
    duplicates: list[ImportRowError]
    invalid: list[ImportRowError]
    warnings: list[ImportRowError]
    dataset: DatasetSummary | None = None


# ----------------------------------------------------------------------------- experiments


def validate_k_values(v: list[int] | None) -> list[int] | None:
    if v is None:
        return None
    if not v or any(k < 1 or k > 100 for k in v):
        raise ValueError("k_values must be 1-100")
    return sorted(set(v))


class JudgeConfigIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    # None = the evaluation defaults (configs/presets.yaml `evaluation`, editable in Settings).
    temperature: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, ge=256, le=8192)
    allow_same_model: bool = Field(
        default=False,
        description="Allow the judge to be the generator model (self-evaluation bias).",
    )


JudgeMetric = Literal[
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
    "citation_accuracy",
    "conflict_handling",
]
ALL_JUDGE_METRICS: list[str] = list(JudgeMetric.__args__)  # type: ignore[attr-defined]


class ExperimentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)
    dataset_id: str
    index_id: str
    mode: Literal["retrieval", "end_to_end"] = "end_to_end"
    retrieval: RetrievalOverrides = Field(default_factory=RetrievalOverrides)
    generation: GenerationOverrides | None = None
    judge: JudgeConfigIn | None = None
    judge_metrics: list[JudgeMetric] | None = None  # None = all applicable
    k_values: list[int] | None = None  # None = the evaluation defaults

    @field_validator("k_values")
    @classmethod
    def _ks(cls, v: list[int] | None) -> list[int] | None:
        return validate_k_values(v)


class RetrievalMatrixCreate(BaseModel):
    """Create one retrieval-only experiment per (method, reranking) combination."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name_prefix: str = Field(default="Retrieval matrix", min_length=1, max_length=200)
    dataset_id: str
    index_id: str
    methods: list[Literal["dense", "bm25", "hybrid"]] = Field(
        default_factory=lambda: ["dense", "bm25", "hybrid"]
    )
    rerank: list[bool] = Field(default_factory=lambda: [False, True])
    retrieval: RetrievalOverrides = Field(default_factory=RetrievalOverrides)
    k_values: list[int] | None = None

    @field_validator("k_values")
    @classmethod
    def _ks(cls, v: list[int] | None) -> list[int] | None:
        return validate_k_values(v)


class ExperimentOut(BaseModel):
    id: str
    name: str
    description: str | None
    mode: str
    config_hash: str
    configuration: dict[str, Any]
    dataset_id: str
    dataset_name: str | None
    dataset_version: int
    dataset_hash: str
    question_count: int
    index_id: str | None
    document_ids: list[str]
    status: str
    created_at: datetime
    runs: list[dict[str, Any]] = Field(default_factory=list)
    reused: bool = False


class ExperimentUpdate(BaseModel):
    """Only descriptive fields; the configuration of an experiment is immutable."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=4000)

    @field_validator("name")
    @classmethod
    def _name_not_null(cls, v: str | None) -> str:
        return require_name(v)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_ids: list[str] = Field(min_length=2, max_length=8)  # 8 = categorical palette size
    baseline_run_id: str | None = None
    allow_unpaired: bool = False
