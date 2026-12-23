"""Retry with exponential backoff + jitter for external provider calls.

Providers translate their SDK exceptions into :class:`TransientProviderError`
(retryable - timeouts, 5xx, 429) or raise anything else (not retried). A 429 can
carry ``retry_after`` seconds, which overrides the computed backoff.

After the final attempt the error is re-raised as :class:`ProviderError` /
:class:`RateLimitedError` - failures are never swallowed.

A wait the provider asks for (``Retry-After`` or "try again in ...") is honoured in full up
to ``max_rate_limit_wait_s`` (default 120 s, e.g. per-minute quotas). A 429 is not retried
when retrying cannot succeed in time (a longer wait, or an exhausted daily quota): the caller
gets a ``rate_limited`` / ``provider_quota_exhausted`` error with ``retry_after_s`` at once
instead of minutes of pointless backoff.
"""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import structlog

from app.core.errors import ProviderError, RateLimitedError
from app.core.secrets import redact

log = structlog.get_logger(__name__)


class TransientProviderError(Exception):
    """A retryable provider failure."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        rate_limited: bool = False,
        quota_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.rate_limited = rate_limited
        self.quota_exhausted = quota_exhausted


_WAIT = re.compile(
    r"(?:try again|retry) in\s+(?:(?P<h>\d+)h)?(?:(?P<m>\d+)m(?!s))?(?:(?P<s>\d+(?:\.\d+)?)s)?",
    re.IGNORECASE,
)
_DAILY = re.compile(r"per ?day|\b(?:TPD|RPD)\b|daily", re.IGNORECASE)


def rate_limit_hints(message: str) -> tuple[float | None, bool]:
    """(seconds to wait, daily quota exhausted) read from a provider's 429 message.

    Groq: "... on tokens per day (TPD) ... Please try again in 1h2m3.5s";
    Gemini: "... GenerateRequestsPerDayPerProjectPerModel ... Please retry in 41.2s".
    """
    wait = None
    m = _WAIT.search(message or "")
    if m and any(m.group(g) for g in ("h", "m", "s")):
        wait = (
            int(m.group("h") or 0) * 3600 + int(m.group("m") or 0) * 60 + float(m.group("s") or 0)
        )
    return wait, bool(_DAILY.search(message or ""))


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    jitter: float = 0.25  # +/- fraction of the delay
    max_rate_limit_wait_s: float = 120.0  # longest provider-requested wait that is honoured

    def delay_for(self, attempt: int, retry_after: float | None = None) -> float:
        """Delay before retry number ``attempt`` (1-based)."""
        if retry_after is not None and retry_after >= 0:
            return min(retry_after, self.max_rate_limit_wait_s)
        delay = min(self.base_delay_s * (2 ** (attempt - 1)), self.max_delay_s)
        spread = delay * self.jitter
        return max(0.0, delay + random.uniform(-spread, spread))


def call_with_retry[T](
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    operation: str,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn`` retrying on :class:`TransientProviderError`.

    ``sleep`` is injectable so tests run instantly.
    """
    last: TransientProviderError | None = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except TransientProviderError as exc:
            last = exc
            too_long = (
                exc.retry_after is not None and exc.retry_after > policy.max_rate_limit_wait_s
            )
            if exc.rate_limited and (exc.quota_exhausted or too_long):
                raise RateLimitedError(
                    f"{operation}: "
                    + ("daily quota exhausted" if exc.quota_exhausted else "rate limited")
                    + (f"; retry in {exc.retry_after:.0f}s" if exc.retry_after else ""),
                    code="provider_quota_exhausted" if exc.quota_exhausted else "rate_limited",
                    details={
                        "operation": operation,
                        "attempts": attempt,
                        "retry_after_s": exc.retry_after,
                        "last_error": redact(str(exc)),
                    },
                ) from exc
            if attempt == policy.max_attempts:
                break
            delay = policy.delay_for(attempt, exc.retry_after)
            log.warning(
                "provider_retry",
                operation=operation,
                attempt=attempt,
                delay_s=round(delay, 2),
                rate_limited=exc.rate_limited,
                error=redact(str(exc)),
            )
            sleep(delay)

    assert last is not None
    details = {
        "operation": operation,
        "attempts": policy.max_attempts,
        "last_error": redact(str(last)),
    }
    if last.rate_limited:
        raise RateLimitedError(
            f"{operation}: rate limited after retries", details=details
        ) from last
    raise ProviderError(f"{operation}: failed after retries", details=details) from last
