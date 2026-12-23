"""In-process background job runner with DB-persisted status (polled by the UI).

Deliberately simple (no broker): a ThreadPoolExecutor plus the ``jobs`` table.
``inline=True`` runs jobs synchronously - used by tests for determinism.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import structlog
from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import redact
from app.db.base import utcnow
from app.db.models import Job, JobStatus

log = structlog.get_logger(__name__)


@dataclass
class JobContext:
    job_id: str
    session_factory: sessionmaker[Session]

    def progress(self, done: int, total: int | None = None) -> None:
        with self.session_factory() as s:
            values: dict[str, Any] = {"progress": done}
            if total is not None:
                values["total"] = total
            s.execute(update(Job).where(Job.id == self.job_id).values(**values))
            s.commit()


JobFn = Callable[[JobContext], dict[str, Any] | None]


class JobRunner:
    def __init__(
        self, session_factory: sessionmaker[Session], *, max_workers: int = 2, inline: bool = False
    ) -> None:
        self._sf = session_factory
        self._inline = inline
        self._pool = None if inline else ThreadPoolExecutor(max_workers, thread_name_prefix="job")
        self._futures: dict[str, Future] = {}

    def submit(self, job_type: str, payload: dict[str, Any], fn: JobFn) -> str:
        with self._sf() as s:
            job = Job(type=job_type, payload=payload, status=JobStatus.QUEUED)
            s.add(job)
            s.commit()
            job_id = job.id
        if self._inline:
            self._run(job_id, fn)
        else:
            assert self._pool is not None
            self._futures[job_id] = self._pool.submit(self._run, job_id, fn)
        return job_id

    def _set(self, job_id: str, **values: Any) -> None:
        with self._sf() as s:
            s.execute(update(Job).where(Job.id == job_id).values(**values))
            s.commit()

    def _run(self, job_id: str, fn: JobFn) -> None:
        bound = structlog.contextvars.bound_contextvars(job_id=job_id)
        with bound:
            self._set(job_id, status=JobStatus.RUNNING, started_at=utcnow())
            try:
                result = fn(JobContext(job_id=job_id, session_factory=self._sf)) or {}
                status = result.pop("_status", JobStatus.SUCCEEDED)
                self._set(job_id, status=status, result=result, finished_at=utcnow())
                log.info("job_finished", status=status)
            except Exception as exc:
                log.exception("job_failed", error_type=type(exc).__name__)
                self._set(
                    job_id,
                    status=JobStatus.FAILED,
                    error=redact(f"{type(exc).__name__}: {exc}")[:2000],
                    finished_at=utcnow(),
                )
            finally:
                self._futures.pop(job_id, None)

    def wait_all(self, timeout: float | None = None) -> None:
        for f in list(self._futures.values()):
            f.result(timeout=timeout)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)


def mark_interrupted_jobs(session_factory: sessionmaker[Session]) -> int:
    """At startup: jobs left queued/running by a previous process can never finish."""
    with session_factory() as s:
        res = s.execute(
            update(Job)
            .where(Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING]))
            .values(
                status=JobStatus.INTERRUPTED,
                error="Process stopped before the job finished",
                finished_at=utcnow(),
            )
        )
        s.commit()
        return res.rowcount or 0
