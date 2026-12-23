"""Explicit, user-triggered connection checks for API providers.

A check lists the provider's models (a free metadata request: no generation, no tokens).
It proves the key is accepted and the API is reachable, and shows whether each configured
catalog model is offered to this key. It does NOT prove that a model completes requests;
that is the separate "live-verified" status recorded from real calls.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.config import AppConfig, Settings

API_PROVIDERS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
MAX_MODELS = 500


@dataclass
class CheckResult:
    ok: bool
    # reachable | not_configured | auth_error | rate_limited | timeout | unreachable | error
    status: str
    latency_ms: float | None = None
    message: str | None = None
    available_models: set[str] = field(default_factory=set)


def _list_groq(key: str, timeout_s: float) -> set[str]:
    import groq

    client = groq.Groq(api_key=key, timeout=timeout_s, max_retries=0)
    return {m.id for m in client.models.list().data}


def _list_gemini(key: str, timeout_s: float) -> set[str]:
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
    )
    names: set[str] = set()
    for i, m in enumerate(client.models.list(config={"page_size": 100})):
        if i >= MAX_MODELS:
            break
        name = getattr(m, "name", "") or ""
        names.add(name.removeprefix("models/"))
    return names


LISTERS: dict[str, Callable[[str, float], set[str]]] = {"groq": _list_groq, "gemini": _list_gemini}


def classify(exc: BaseException) -> tuple[str, str]:
    """Map an SDK exception to (status, short message) without echoing request data."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    try:
        status_code = int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        status_code = None
    name = type(exc).__name__
    if status_code in (401, 403) or "Authentication" in name or "PermissionDenied" in name:
        return "auth_error", f"The provider rejected the API key (HTTP {status_code or 401})"
    if status_code == 429 or "RateLimit" in name:
        return "rate_limited", "Rate limited by the provider (HTTP 429); try again later"
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)) or "Timeout" in name:
        return "timeout", "The provider did not respond in time"
    if isinstance(exc, (httpx.TransportError, ConnectionError)) or "Connection" in name:
        return "unreachable", "Could not connect to the provider (network or DNS)"
    if status_code:
        return "error", f"The provider returned HTTP {status_code} ({name})"
    return "error", f"Connection check failed ({name})"


def check_provider(
    provider: str,
    settings: Settings,
    listers: dict[str, Callable[[str, float], set[str]]] | None = None,
) -> CheckResult:
    env = API_PROVIDERS[provider]
    secret = getattr(settings, f"{provider}_api_key")
    if secret is None:
        return CheckResult(False, "not_configured", message=f"{env} is not set")
    lister = (listers or LISTERS)[provider]
    t0 = time.perf_counter()
    try:
        models = lister(secret.get_secret_value(), min(settings.request_timeout_s, 20.0))
    except Exception as exc:  # noqa: BLE001 - reported to the user, classified
        status, message = classify(exc)
        return CheckResult(False, status, message=message)
    latency = round((time.perf_counter() - t0) * 1000, 1)
    return CheckResult(True, "reachable", latency_ms=latency, available_models=models)


def catalog_models(cfg: AppConfig, provider: str) -> list[str]:
    entries = [*cfg.models.llm, *cfg.models.embedding]
    return sorted({e.model for e in entries if e.provider == provider})


def model_listing(cfg: AppConfig, provider: str, available: set[str]) -> dict[str, Any]:
    return {m: m in available for m in catalog_models(cfg, provider)}
