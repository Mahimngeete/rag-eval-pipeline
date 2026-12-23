"""Minimal-cost, user-triggered verification of one catalog model with a real request.

"Verified" means a real request of that exact model completed. The request goes through
the same instrumented provider instance the app uses, so the success (or failure) is
recorded by :class:`ActivityRecorder` like any other real call - fakes are never
instrumented and can never produce "verified".

Cost is kept minimal: an LLM gets a one-word reply (``max_tokens`` = 256, enough for the
short hidden reasoning of reasoning models such as gpt-oss; the reply itself is one word);
an embedding model embeds one short query. The embedding cache is bypassed (a cache hit
proves nothing). The model must be in ``configs/models.yaml``; it is never substituted.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from app.core.config import AppConfig
from app.core.errors import AppError, NotFoundError
from app.core.secrets import redact
from app.services.generation.base import Message
from app.services.providers.provenance import is_real_instance

LLM_MAX_TOKENS = 256
LLM_PROMPT = [
    Message("system", "You are a connectivity check. Reply with the single word OK."),
    Message("user", "Reply with OK."),
]
EMBED_TEXT = "connectivity check"


@dataclass
class VerifyResult:
    ok: bool  # the request completed
    kind: str
    provider: str
    model: str
    latency_ms: float | None = None
    code: str | None = None
    message: str | None = None
    details: dict[str, Any] | None = None
    real: bool = True  # False: a fake / test provider answered - never "verified"

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verified": self.ok and self.real,
            "real_provider": self.real,
            "kind": self.kind,
            "provider": self.provider,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "code": self.code,
            "message": self.message,
            "details": self.details or {},
        }


def catalog_entry(cfg: AppConfig, kind: str, provider: str, model: str) -> None:
    entries = {"llm": cfg.models.llm, "embedding": cfg.models.embedding}.get(kind, [])
    if not any(e.provider == provider and e.model == model for e in entries):
        raise NotFoundError(
            f"{kind} model '{provider}/{model}' is not in configs/models.yaml",
            code="model_not_in_catalog",
            details={"kind": kind, "provider": provider, "model": model},
        )


def verify_model(
    kind: str, provider: str, model: str, *, llm_registry: Any, embedding_registry: Any
) -> VerifyResult:
    """Send one minimal real request. Provider failures are returned, not raised."""
    t0 = time.perf_counter()
    try:
        if kind == "llm":
            llm = llm_registry.get(provider, model)
            real = is_real_instance(llm)
            r = llm.generate(LLM_PROMPT, temperature=0.0, max_tokens=LLM_MAX_TOKENS)
            details = {
                "reply": r.text.strip()[:40],
                "finish_reason": r.finish_reason,
                "input_tokens": r.usage.input_tokens,
                "output_tokens": r.usage.output_tokens,
            }
            latency = r.latency_ms
        else:
            emb = embedding_registry.get(provider, model)
            inner = getattr(emb, "inner", emb)  # bypass the embedding cache
            real = is_real_instance(inner)
            vector = inner.embed_query(EMBED_TEXT)
            details = {"dimension": len(vector)}
            latency = round((time.perf_counter() - t0) * 1000, 1)
    except AppError as exc:
        return VerifyResult(
            False, kind, provider, model, code=exc.code, message=exc.message, details=exc.details
        )
    except Exception as exc:  # noqa: BLE001 - an SDK may raise anything; report it, redacted
        return VerifyResult(
            False,
            kind,
            provider,
            model,
            code="provider_exception",
            message=redact(f"{type(exc).__name__}: {exc}")[:300],
        )
    message = None if real else "A fake/test provider answered: this is not a live verification"
    return VerifyResult(
        True, kind, provider, model, latency_ms=latency, details=details, real=real, message=message
    )
