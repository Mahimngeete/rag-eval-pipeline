"""Record the outcome of real provider calls ("live-verified" status).

Three different facts are kept apart in the UI:

* key configured  - from the environment (``Settings``), nothing is called;
* reachable       - an explicit connection check (``check.py``), stored with kind
  ``connection``;
* live-verified   - a real request of that model completed successfully; recorded here.

Only the real provider implementations are instrumented, by the setup factories that
build them (``instrument``), so fakes or test doubles can never mark a model verified.
Error messages are sanitised: configured secrets are redacted and text is truncated.
Recording never breaks the call it observes.
"""

from __future__ import annotations

import functools
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import redact
from app.db.base import utcnow
from app.db.models.settings import ProviderActivity

log = structlog.get_logger(__name__)

MAX_MESSAGE = 300
SUCCESS_FLUSH_S = 10.0  # successes are aggregated; failures are written at once


def sanitize(message: str, secrets: Iterable[str]) -> str:
    out = redact(message or "")
    for s in secrets:
        if s:
            out = out.replace(s, "***")
    out = " ".join(out.split())
    return out[:MAX_MESSAGE] + ("…" if len(out) > MAX_MESSAGE else "")


def error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    return str(code) if isinstance(code, str) and code else type(exc).__name__


class ActivityRecorder:
    def __init__(
        self,
        session_factory: Callable[[], sessionmaker[Session]] | None = None,
        secrets: Iterable[str] = (),
        flush_interval_s: float = SUCCESS_FLUSH_S,
    ) -> None:
        self._factory = session_factory
        self._secrets = [s for s in secrets if s]
        self._flush_interval = flush_interval_s
        self._lock = threading.Lock()
        # key -> [pending success count, last latency, last success time, last flush time]
        self._pending: dict[tuple[str, str, str], list[Any]] = {}

    # ------------------------------------------------------------------ recording
    def success(self, kind: str, provider: str, model: str, latency_ms: float | None) -> None:
        key = (kind, provider, model or "")
        now = time.monotonic()
        with self._lock:
            entry = self._pending.setdefault(key, [0, None, None, None])
            entry[0] += 1
            entry[1] = latency_ms
            entry[2] = utcnow()
            due = entry[3] is None or now - entry[3] >= self._flush_interval
            if due:
                entry[3] = now
        if due:
            self._flush_key(key)

    def failure(self, kind: str, provider: str, model: str, exc: BaseException) -> None:
        key = (kind, provider, model or "")
        self._flush_key(key, error=exc)

    def flush(self) -> None:
        with self._lock:
            keys = [k for k, v in self._pending.items() if v[0]]
        for key in keys:
            self._flush_key(key)

    def _flush_key(self, key: tuple[str, str, str], error: BaseException | None = None) -> None:
        with self._lock:
            entry = self._pending.get(key)
            count, latency, success_at = (
                (entry[0], entry[1], entry[2]) if entry else (0, None, None)
            )
            if entry:
                entry[0] = 0
        if not count and error is None:
            return
        try:
            sf = self._sessionmaker()
            with sf() as s:
                row = self._row(s, *key)
                if count:
                    row.success_count += count
                    row.last_success_at = success_at
                    row.last_latency_ms = round(latency, 1) if latency is not None else None
                if error is not None:
                    row.failure_count += 1
                    row.last_error_at = utcnow()
                    row.last_error_code = error_code(error)[:64]
                    row.last_error_message = sanitize(str(error), self._secrets)
                s.commit()
        except Exception as exc:  # noqa: BLE001 - never break the observed call
            log.warning(
                "provider_activity_not_recorded",
                kind=key[0],
                provider=key[1],
                error=type(exc).__name__,
            )

    # ------------------------------------------------------------------ connection checks
    def record_connection(
        self,
        provider: str,
        *,
        ok: bool,
        latency_ms: float | None,
        code: str | None,
        message: str | None,
        details: dict[str, Any],
    ) -> None:
        sf = self._sessionmaker()
        with sf() as s:
            row = self._row(s, "connection", provider, "")
            row.details = {**details, "status": code or "reachable"}
            if ok:
                row.success_count += 1
                row.last_success_at = utcnow()
                row.last_latency_ms = latency_ms
            else:
                row.failure_count += 1
                row.last_error_at = utcnow()
                row.last_error_code = code
                row.last_error_message = sanitize(message or "", self._secrets)
            s.commit()

    # ------------------------------------------------------------------ helpers
    def _sessionmaker(self) -> sessionmaker[Session]:
        if self._factory is not None:
            return self._factory()
        from app.db.session import get_sessionmaker

        return get_sessionmaker()

    @staticmethod
    def _row(s: Session, kind: str, provider: str, model: str) -> ProviderActivity:
        row = s.scalar(
            select(ProviderActivity).where(
                ProviderActivity.kind == kind,
                ProviderActivity.provider == provider,
                ProviderActivity.model == model,
            )
        )
        if row is None:
            row = ProviderActivity(
                kind=kind, provider=provider, model=model, success_count=0, failure_count=0
            )
            s.add(row)
        return row


def instrument[T](
    obj: T,
    recorder: ActivityRecorder | None,
    *,
    kind: str,
    provider: str,
    model: str,
    methods: tuple[str, ...],
) -> T:
    """Wrap ``methods`` of a real provider instance so each outcome is recorded.

    Calls with an empty first argument (e.g. ``embed_documents([])``) do no provider work
    and are not recorded.
    """
    if recorder is None:
        return obj
    for name in methods:
        fn = getattr(obj, name)

        @functools.wraps(fn)
        def wrapper(*args: Any, __fn: Callable[..., Any] = fn, **kwargs: Any) -> Any:
            if args and isinstance(args[-1], list) and not args[-1]:
                return __fn(*args, **kwargs)
            t0 = time.perf_counter()
            try:
                out = __fn(*args, **kwargs)
            except Exception as exc:
                recorder.failure(kind, provider, model, exc)
                raise
            recorder.success(kind, provider, model, (time.perf_counter() - t0) * 1000)
            return out

        setattr(obj, name, wrapper)
    return obj
