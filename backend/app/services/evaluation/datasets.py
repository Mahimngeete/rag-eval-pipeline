"""Evaluation datasets: validation, CSV/JSON import, duplicate detection and versioning.

Ground truth is always human-provided: nothing here generates or "fills in" expected answers
or relevance labels. Questions that lack ground truth are accepted but flagged, and the
metrics that need the missing piece are reported as *not scorable* for them (never 0).

Every change to a dataset's questions bumps ``version`` and recomputes ``content_hash``.
Experiments freeze a snapshot of the questions plus that hash, so later edits never change
what an existing experiment measured.
"""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from collections import Counter
from typing import Any

from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.errors import ConflictError, NotFoundError, ValidationFailedError
from app.core.hashing import config_hash
from app.db.base import utcnow
from app.db.models import Dataset, DatasetQuestion, Document, Experiment
from app.schemas.evaluation import (
    EXPECTS_REFUSAL,
    DatasetSummary,
    ImportReport,
    ImportRowError,
    QuestionIn,
)

MAX_IMPORT_BYTES = 5 * 1024 * 1024
MAX_QUESTIONS = 5000


# ----------------------------------------------------------------------------- helpers


def normalise_question(text: str) -> str:
    """Key used for duplicate detection: case-, accent-, whitespace- and punctuation-insensitive."""
    t = unicodedata.normalize("NFKC", text).casefold()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def question_issues(q: QuestionIn | DatasetQuestion) -> list[str]:
    """Missing ground truth, reported per question (does not block saving)."""
    issues: list[str] = []
    qtype = q.question_type
    has_rel = bool(q.relevant) or bool(q.relevant_chunks)
    if qtype in ("answerable", "conflicting"):
        if not q.expected_answer:
            issues.append("missing_expected_answer")
        if not has_rel:
            issues.append("missing_relevance_labels")
    if qtype == "conflicting" and has_rel:
        refs = q.relevant if isinstance(q.relevant, list) else []
        n_pages = sum(max(1, len(r["pages"] if isinstance(r, dict) else r.pages)) for r in refs)
        if n_pages + len(q.relevant_chunks or {}) < 2:
            issues.append("conflicting_needs_two_sources")
    if q.difficulty is None and qtype not in EXPECTS_REFUSAL:
        issues.append("missing_difficulty")
    return issues


def question_to_dict(q: DatasetQuestion) -> dict[str, Any]:
    return {
        "id": q.id,
        "external_id": q.external_id,
        "question": q.question,
        "expected_answer": q.expected_answer,
        "relevant": q.relevant or [],
        "relevant_chunks": q.relevant_chunks or {},
        "difficulty": q.difficulty,
        "question_type": q.question_type,
        "category": q.category,
        "answerable": q.answerable,
        "position": q.position,
    }


def questions_of(session: Session, dataset_id: str) -> list[DatasetQuestion]:
    return list(
        session.scalars(
            select(DatasetQuestion)
            .where(DatasetQuestion.dataset_id == dataset_id)
            .order_by(DatasetQuestion.position, DatasetQuestion.created_at)
        )
    )


def compute_hash(questions: list[DatasetQuestion]) -> str:
    return config_hash([question_to_dict(q) for q in questions], length=32)


def touch(session: Session, ds: Dataset) -> None:
    """Record a content change: new version + hash (call after modifying questions)."""
    session.flush()
    ds.version = (ds.version or 0) + 1
    ds.content_hash = compute_hash(questions_of(session, ds.id))
    ds.updated_at = utcnow()


def get_dataset_or_404(session: Session, dataset_id: str) -> Dataset:
    ds = session.get(Dataset, dataset_id)
    if ds is None:
        raise NotFoundError(f"Dataset {dataset_id} not found", code="dataset_not_found")
    return ds


def get_question_or_404(session: Session, dataset_id: str, question_id: str) -> DatasetQuestion:
    q = session.get(DatasetQuestion, question_id)
    if q is None or q.dataset_id != dataset_id:
        raise NotFoundError(f"Question {question_id} not found", code="question_not_found")
    return q


def dataset_stats(questions: list[DatasetQuestion]) -> dict[str, Any]:
    issues = Counter(i for q in questions for i in question_issues(q))
    return {
        "questions": len(questions),
        "by_type": dict(Counter(q.question_type for q in questions)),
        "by_difficulty": dict(Counter(q.difficulty or "unset" for q in questions)),
        "with_expected_answer": sum(1 for q in questions if q.expected_answer),
        "with_relevance_labels": sum(1 for q in questions if q.relevant or q.relevant_chunks),
        "issues": dict(issues),
    }


def summary(session: Session, ds: Dataset) -> DatasetSummary:
    qs = questions_of(session, ds.id)
    n_exp = session.scalar(
        select(func.count()).select_from(Experiment).where(Experiment.dataset_id == ds.id)
    )
    return DatasetSummary(
        id=ds.id,
        name=ds.name,
        description=ds.description,
        source_format=ds.source_format,
        version=ds.version,
        content_hash=ds.content_hash,
        created_at=ds.created_at,
        updated_at=ds.updated_at,
        stats=dataset_stats(qs),
        experiment_count=n_exp or 0,
    )


# ----------------------------------------------------------------------------- validation


class _DocIndex:
    """Resolves document references (id or filename) and checks page numbers."""

    def __init__(self, session: Session) -> None:
        self.docs = {d.id: d for d in session.scalars(select(Document))}
        by_name: dict[str, list[Document]] = {}
        for d in self.docs.values():
            for n in {d.filename, d.original_filename}:
                by_name.setdefault(n.casefold(), []).append(d)
        self.by_name = by_name

    def resolve(self, ref: str) -> Document:
        if ref in self.docs:
            return self.docs[ref]
        matches = {d.id: d for d in self.by_name.get(ref.casefold(), [])}
        if len(matches) == 1:
            return next(iter(matches.values()))
        if matches:
            raise ValueError(f"document name '{ref}' is ambiguous; use the document id")
        raise ValueError(f"unknown document '{ref}'")

    def check(self, q: QuestionIn) -> QuestionIn:
        """Resolve filenames to ids and validate pages against the real documents."""
        for r in q.relevant:
            doc = self.resolve(r.document_id)
            r.document_id = doc.id
            if doc.page_count and any(p > doc.page_count for p in r.pages):
                raise ValueError(f"page out of range for '{doc.filename}' ({doc.page_count} pages)")
        seen = Counter(r.document_id for r in q.relevant)
        dupes = [d for d, n in seen.items() if n > 1]
        if dupes:
            raise ValueError("a document is listed more than once in relevant; merge its pages")
        return q


def _errors(exc: ValidationError | ValueError) -> list[str]:
    if isinstance(exc, ValidationError):
        out = []
        for e in exc.errors():
            loc = ".".join(str(x) for x in e["loc"])
            msg = e["msg"].removeprefix("Value error, ")
            out.append(f"{loc}: {msg}" if loc else msg)
        return out
    return [str(exc)]


def validate_question(session: Session, data: dict[str, Any] | QuestionIn) -> QuestionIn:
    """Schema + document/page validation for one question. Raises ValidationFailedError."""
    try:
        q = data if isinstance(data, QuestionIn) else QuestionIn.model_validate(data)
        return _DocIndex(session).check(q)
    except (ValidationError, ValueError) as exc:
        raise ValidationFailedError(
            "Invalid question", code="invalid_question", details={"errors": _errors(exc)}
        ) from exc


def _ensure_unique(
    session: Session, ds: Dataset, q: QuestionIn, exclude_id: str | None = None
) -> None:
    key = normalise_question(q.question)
    for other in questions_of(session, ds.id):
        if other.id == exclude_id:
            continue
        if normalise_question(other.question) == key:
            raise ConflictError(
                "This question already exists in the dataset",
                code="duplicate_question",
                details={"existing_id": other.id},
            )
        if q.external_id and other.external_id == q.external_id:
            raise ConflictError(
                f"external_id '{q.external_id}' is already used in this dataset",
                code="duplicate_external_id",
                details={"existing_id": other.id},
            )


def _apply(row: DatasetQuestion, q: QuestionIn) -> None:
    row.external_id = q.external_id
    row.question = q.question
    row.expected_answer = q.expected_answer
    # JSON mode: page_grades keys become strings, exactly as they are read back from the
    # database, so content_hash is the same before and after a reload.
    row.relevant = [r.model_dump(mode="json") for r in q.relevant]
    row.relevant_chunks = dict(q.relevant_chunks)
    row.difficulty = q.difficulty
    row.question_type = q.question_type
    row.category = q.category
    row.answerable = q.question_type not in EXPECTS_REFUSAL


def add_question(session: Session, ds: Dataset, data: QuestionIn) -> DatasetQuestion:
    q = validate_question(session, data)
    _ensure_unique(session, ds, q)
    n = len(questions_of(session, ds.id))
    if n >= MAX_QUESTIONS:
        raise ValidationFailedError(
            f"A dataset holds at most {MAX_QUESTIONS} questions", code="dataset_too_large"
        )
    row = DatasetQuestion(dataset_id=ds.id, position=n)
    _apply(row, q)
    session.add(row)
    touch(session, ds)
    return row


def update_question(
    session: Session, ds: Dataset, row: DatasetQuestion, data: QuestionIn
) -> DatasetQuestion:
    q = validate_question(session, data)
    _ensure_unique(session, ds, q, exclude_id=row.id)
    _apply(row, q)
    touch(session, ds)
    return row


def delete_question(session: Session, ds: Dataset, row: DatasetQuestion) -> None:
    session.delete(row)
    touch(session, ds)


def delete_dataset(session: Session, ds: Dataset) -> None:
    used = session.scalar(
        select(func.count()).select_from(Experiment).where(Experiment.dataset_id == ds.id)
    )
    if used:
        raise ConflictError(
            f"The dataset is used by {used} experiment(s); delete those first so that "
            "recorded results never lose their dataset",
            code="dataset_in_use",
            details={"experiments": used},
        )
    session.delete(ds)


# ----------------------------------------------------------------------------- import


def _parse_pages(value: str) -> list[int]:
    pages: set[int] = set()
    for part in re.split(r"[;,\s]+", value.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m:
            a, b = int(m[1]), int(m[2])
            if b < a or b - a > 1000:
                raise ValueError(f"invalid page range '{part}'")
            pages |= set(range(a, b + 1))
        elif part.isdigit():
            pages.add(int(part))
        else:
            raise ValueError(f"invalid page '{part}'")
    return sorted(pages)


def _parse_chunk_grades(value: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in re.split(r"[;\s]+", value.strip()):
        if not part:
            continue
        cid, _, grade = part.partition(":")
        out[cid] = int(grade) if grade else 1
    return out


CSV_ALIASES = {
    "id": "external_id",
    "question_id": "external_id",
    "answer": "expected_answer",
    "ground_truth": "expected_answer",
    "reference": "expected_answer",
    "type": "question_type",
    "document": "document_id",
    "doc": "document_id",
}


def _csv_row_to_question(row: dict[str, str]) -> dict[str, Any]:
    r = {
        CSV_ALIASES.get(k.strip().casefold(), k.strip().casefold()): (v or "").strip()
        for k, v in row.items()
        if k
    }
    q: dict[str, Any] = {
        k: r[k]
        for k in ("external_id", "question", "expected_answer", "difficulty", "category")
        if r.get(k)
    }
    if r.get("difficulty"):
        q["difficulty"] = r["difficulty"].casefold()
    if r.get("question_type"):
        q["question_type"] = r["question_type"].casefold().replace("-", "_").replace(" ", "_")
    if r.get("relevant"):
        q["relevant"] = json.loads(r["relevant"])
    elif r.get("document_id"):
        ref: dict[str, Any] = {"document_id": r["document_id"]}
        if r.get("pages"):
            ref["pages"] = _parse_pages(r["pages"])
        if r.get("grade"):
            ref["grade"] = int(r["grade"])
        q["relevant"] = [ref]
    elif r.get("pages"):
        raise ValueError("pages given without a document")
    if r.get("relevant_chunks"):
        q["relevant_chunks"] = _parse_chunk_grades(r["relevant_chunks"])
    return q


def parse_import(raw: bytes, filename: str) -> tuple[str, list[dict[str, Any] | Exception]]:
    """Decode a CSV / JSON / JSONL upload into raw question dicts (or a per-row error)."""
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValidationFailedError(
            f"The file is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB",
            code="file_too_large",
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationFailedError("The file is not UTF-8 text", code="invalid_encoding") from exc
    if not text.strip():
        raise ValidationFailedError("The file is empty", code="empty_file")
    name = filename.casefold()
    rows: list[dict[str, Any] | Exception] = []
    if name.endswith(".csv"):
        fmt = "csv"
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames or "question" not in {
            f.strip().casefold() for f in reader.fieldnames if f
        }:
            raise ValidationFailedError(
                "The CSV needs a header row with at least a 'question' column",
                code="invalid_csv",
            )
        for row in reader:
            try:
                rows.append(_csv_row_to_question(row))
            except (ValueError, json.JSONDecodeError) as exc:
                exc.question = (row.get("question") or "").strip()[:200] or None  # for the report
                rows.append(exc)
    elif name.endswith(".jsonl"):
        fmt = "jsonl"
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                rows.append(obj if isinstance(obj, dict) else ValueError("not a JSON object"))
            except json.JSONDecodeError as exc:
                rows.append(ValueError(f"invalid JSON: {exc.msg}"))
    elif name.endswith(".json"):
        fmt = "json"
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValidationFailedError(
                f"Invalid JSON: {exc.msg} (line {exc.lineno})", code="invalid_json"
            ) from exc
        if isinstance(data, dict):
            data = data.get("questions")
        if not isinstance(data, list):
            raise ValidationFailedError(
                "JSON must be a list of questions or an object with a 'questions' list",
                code="invalid_json",
            )
        rows = [o if isinstance(o, dict) else ValueError("not a JSON object") for o in data]
    else:
        raise ValidationFailedError(
            "Unsupported file type; use .csv, .json or .jsonl", code="unsupported_format"
        )
    if not rows:
        raise ValidationFailedError("The file contains no questions", code="empty_file")
    if len(rows) > MAX_QUESTIONS:
        raise ValidationFailedError(
            f"At most {MAX_QUESTIONS} questions per import", code="dataset_too_large"
        )
    return fmt, rows


def import_questions(
    session: Session, ds: Dataset, raw: bytes, filename: str, *, dry_run: bool = False
) -> ImportReport:
    """Validate every row; import the valid, non-duplicate ones (unless ``dry_run``).

    Invalid rows and duplicates (within the file or against the dataset) are reported row by
    row, never silently dropped. Rows with missing ground truth are imported with warnings.
    """
    fmt, rows = parse_import(raw, filename)
    docs = _DocIndex(session)
    existing = questions_of(session, ds.id)
    seen_q = {normalise_question(q.question): f"existing question {q.id}" for q in existing}
    seen_ext = {q.external_id: f"existing question {q.id}" for q in existing if q.external_id}
    invalid, dupes, warns, valid = [], [], [], []
    for i, item in enumerate(rows, start=1):
        label = item if isinstance(item, dict) else {}
        ext = str(label.get("external_id") or "") or None
        text = str(label.get("question") or "")[:200] or None
        if isinstance(item, Exception):
            invalid.append(
                ImportRowError(row=i, question=getattr(item, "question", None), errors=[str(item)])
            )
            continue
        try:
            q = docs.check(QuestionIn.model_validate(item))
        except (ValidationError, ValueError) as exc:
            invalid.append(
                ImportRowError(row=i, external_id=ext, question=text, errors=_errors(exc))
            )
            continue
        key = normalise_question(q.question)
        clash = seen_q.get(key) or (seen_ext.get(q.external_id) if q.external_id else None)
        if clash:
            dupes.append(
                ImportRowError(
                    row=i, external_id=ext, question=text, errors=[f"duplicate of {clash}"]
                )
            )
            continue
        seen_q[key] = f"row {i}"
        if q.external_id:
            seen_ext[q.external_id] = f"row {i}"
        issues = question_issues(q)
        if issues:
            warns.append(ImportRowError(row=i, external_id=ext, question=text, errors=issues))
        valid.append(q)
    if len(existing) + len(valid) > MAX_QUESTIONS:
        raise ValidationFailedError(
            f"A dataset holds at most {MAX_QUESTIONS} questions", code="dataset_too_large"
        )
    if not dry_run and valid:
        for n, q in enumerate(valid, start=len(existing)):
            row = DatasetQuestion(dataset_id=ds.id, position=n)
            _apply(row, q)
            session.add(row)
        ds.source_format = ds.source_format or fmt
        touch(session, ds)
    return ImportReport(
        dry_run=dry_run,
        format=fmt,
        rows=len(rows),
        imported=0 if dry_run else len(valid),
        duplicates=dupes,
        invalid=invalid,
        warnings=warns,
    )


def export_questions(session: Session, ds: Dataset) -> dict[str, Any]:
    """Round-trippable JSON export (re-importable with the same ground truth)."""
    keys = (
        "external_id",
        "question",
        "expected_answer",
        "relevant",
        "relevant_chunks",
        "difficulty",
        "question_type",
        "category",
    )
    return {
        "name": ds.name,
        "description": ds.description,
        "version": ds.version,
        "content_hash": ds.content_hash,
        "questions": [
            {k: v for k, v in question_to_dict(q).items() if k in keys}
            for q in questions_of(session, ds.id)
        ],
    }
