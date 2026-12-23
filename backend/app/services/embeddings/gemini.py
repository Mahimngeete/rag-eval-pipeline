"""Google Gemini embeddings (``google-genai`` SDK).

Reliability:
* batches of ``batch_size`` texts per request;
* client-side RPM limiter (shared per provider) before every request;
* retries with exponential backoff on 429 / 5xx / 408 / timeouts / connection errors,
  honouring ``Retry-After``; other 4xx fail immediately with a specific code;
* every response is validated (count, dimension, finite) before use.

``gemini-embedding-001`` vectors are only unit-length at full dimensionality; with
``output_dimensionality`` they are not, so all vectors are L2-normalised.
"""

from __future__ import annotations

from typing import Any

import httpx
import structlog

from app.core.errors import ProviderError, ProviderNotConfiguredError
from app.core.rate_limit import RateLimiter
from app.core.retry import (
    RetryPolicy,
    TransientProviderError,
    call_with_retry,
    rate_limit_hints,
)
from app.core.secrets import redact
from app.services.embeddings.base import (
    EmbeddingProvider,
    EmbeddingSpec,
    InvalidProviderResponseError,
    batched,
    l2_normalize,
    validate_vectors,
)

log = structlog.get_logger(__name__)

_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
_PERMANENT_CODES = {
    400: "provider_bad_request",
    401: "provider_auth_error",
    403: "provider_auth_error",
    404: "model_not_found",
}


def _retry_after(exc: Any) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) or {}
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def translate_gemini_error(exc: Exception) -> Exception:
    """Map SDK / transport exceptions to retryable or permanent errors."""
    from google.genai import errors as genai_errors

    if isinstance(exc, genai_errors.APIError):
        code = int(getattr(exc, "code", 0) or 0)
        msg = redact(getattr(exc, "message", None) or str(exc))
        if code in _TRANSIENT_STATUS:
            hinted, daily = rate_limit_hints(msg) if code == 429 else (None, False)
            header = _retry_after(exc)
            return TransientProviderError(
                f"Gemini HTTP {code}: {msg}",
                rate_limited=code == 429,
                retry_after=header if header is not None else hinted,
                quota_exhausted=daily,
            )
        return ProviderError(
            f"Gemini rejected the request (HTTP {code}): {msg}",
            code=_PERMANENT_CODES.get(code, "provider_error"),
            details={"status": code},
        )
    if isinstance(exc, httpx.TimeoutException | TimeoutError):
        return TransientProviderError(redact(f"Gemini request timed out: {exc}"))
    if isinstance(exc, httpx.TransportError | ConnectionError):
        return TransientProviderError(redact(f"Gemini connection error: {exc}"))
    return exc


class GeminiEmbeddingProvider(EmbeddingProvider):
    DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
    QUERY_TASK = "RETRIEVAL_QUERY"

    def __init__(
        self,
        model: str,
        dimension: int,
        *,
        api_key: str | None,
        params: dict[str, Any] | None = None,
        batch_size: int = 100,
        timeout_s: float = 60.0,
        retry: RetryPolicy | None = None,
        rate_limiter: RateLimiter | None = None,
        client: Any = None,  # injected in tests
        sleep: Any = None,  # injected in tests (retry backoff)
    ) -> None:
        if client is None and not api_key:
            raise ProviderNotConfiguredError(
                "GEMINI_API_KEY is not set; Gemini embeddings are unavailable",
                code="provider_not_configured",
            )
        params = dict(params or {})
        self._spec = EmbeddingSpec("gemini", model, dimension, params)
        self.batch_size = batch_size
        self.retry = retry or RetryPolicy()
        self.rate_limiter = rate_limiter
        self._sleep = sleep
        if client is None:
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
            )
        self._client = client

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _config(self, task_type: str) -> Any:
        from google.genai import types

        dim = self._spec.params.get("output_dimensionality")
        return types.EmbedContentConfig(task_type=task_type, output_dimensionality=dim)

    def _request(self, batch: list[str], task_type: str) -> list[list[float]]:
        try:
            resp = self._client.models.embed_content(
                model=self._spec.model, contents=batch, config=self._config(task_type)
            )
        except Exception as exc:
            raise translate_gemini_error(exc) from exc
        embeddings = getattr(resp, "embeddings", None)
        if not embeddings:
            raise InvalidProviderResponseError("Gemini returned no embeddings")
        values = [getattr(e, "values", None) or [] for e in embeddings]
        return validate_vectors(
            values, expected_count=len(batch), dimension=self._spec.dimension, source="gemini"
        )

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in batched(texts, self.batch_size):
            if self.rate_limiter is not None:
                self.rate_limiter.acquire()
            kwargs = {"sleep": self._sleep} if self._sleep else {}
            out.extend(
                call_with_retry(
                    lambda b=batch: self._request(b, task_type),
                    policy=self.retry,
                    operation=f"gemini.embed[{self._spec.model}]",
                    **kwargs,
                )
            )
        return l2_normalize(out)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, self.DOCUMENT_TASK) if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], self.QUERY_TASK)[0]
