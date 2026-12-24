"""Maps provider SDK and transport errors to the app's retryable / permanent errors.

Used by every API provider (LLM and embedding), so the same HTTP status always means the
same error code. Messages are redacted: an SDK error can echo the API key.
"""

from __future__ import annotations

from typing import Any

import httpx

from app.core.errors import ProviderError
from app.core.retry import TransientProviderError, rate_limit_hints
from app.core.secrets import redact

TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
PERMANENT_CODES = {
    400: "provider_bad_request",
    401: "provider_auth_error",
    403: "provider_auth_error",
    404: "model_not_found",
    413: "provider_request_too_large",
    422: "provider_bad_request",
}


def retry_after_from(response: Any) -> float | None:
    headers = getattr(response, "headers", None) or {}
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def status_error(provider: str, status: int, message: str, retry_after: float | None) -> Exception:
    message = redact(message)
    if status in TRANSIENT_STATUS:
        hinted, daily = rate_limit_hints(message) if status == 429 else (None, False)
        return TransientProviderError(
            f"{provider} HTTP {status}: {message}",
            rate_limited=status == 429,
            retry_after=retry_after if retry_after is not None else hinted,
            quota_exhausted=daily,
        )
    code = PERMANENT_CODES.get(status, "provider_error")
    hint = " - check the API key" if code == "provider_auth_error" else ""
    return ProviderError(
        f"{provider} rejected the request (HTTP {status}){hint}: {message}",
        code=code,
        details={"provider": provider, "status": status},
    )


def translate_gemini_error(exc: Exception) -> Exception:
    """The error to raise for a google-genai or httpx exception; others are returned as is."""
    from google.genai import errors as genai_errors

    if isinstance(exc, genai_errors.APIError):
        status = int(getattr(exc, "code", 0) or 0)
        message = getattr(exc, "message", None) or str(exc)
        response = getattr(exc, "response", None)
        return status_error("Gemini", status, message, retry_after_from(response))
    if isinstance(exc, httpx.TimeoutException | TimeoutError):
        return TransientProviderError(redact(f"Gemini request timed out: {exc}"))
    if isinstance(exc, httpx.TransportError | ConnectionError):
        return TransientProviderError(redact(f"Gemini connection error: {exc}"))
    return exc
