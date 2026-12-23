"""Build the LLM and reranker registries from settings + the model catalog."""

from __future__ import annotations

from app.core.config import AppConfig, ModelEntry, Settings
from app.core.model_registry import ModelRegistry
from app.core.rate_limit import RateLimiter
from app.core.retry import RetryPolicy
from app.services.generation.base import LLMProvider
from app.services.providers.activity import ActivityRecorder, instrument
from app.services.retrieval.rerank import CrossEncoderReranker, Reranker


def _policy(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=settings.max_retries,
        base_delay_s=settings.retry_base_delay_s,
        max_delay_s=settings.retry_max_delay_s,
    )


def build_llm_registry(
    settings: Settings, cfg: AppConfig, recorder: ActivityRecorder | None = None
) -> ModelRegistry[LLMProvider]:
    reg: ModelRegistry[LLMProvider] = ModelRegistry("llm", cfg.models.llm)
    enabled = set(settings.enabled_llm_providers)
    limits = cfg.presets.get("rate_limits") or {}
    keys = {"groq": settings.groq_api_key, "gemini": settings.gemini_api_key}
    env = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
    for name in ("groq", "gemini"):
        if name not in enabled:
            continue
        secret = keys[name]
        if secret is None:
            reg.register_unavailable(name, f"{env[name]} is not set in the backend environment")
            continue
        limiter = RateLimiter(int(limits.get(name, 30)), 60.0)  # shared by the provider's models
        key = secret.get_secret_value()

        def factory(
            e: ModelEntry, name: str = name, key: str = key, limiter: RateLimiter = limiter
        ) -> LLMProvider:
            from app.services.generation.providers import GeminiLLM, GroqLLM

            cls = GroqLLM if name == "groq" else GeminiLLM
            llm = cls(
                e.model,
                api_key=key,
                timeout_s=settings.request_timeout_s,
                params=e.params,
                retry=_policy(settings),
                rate_limiter=limiter,
            )
            return instrument(
                llm, recorder, kind="llm", provider=name, model=e.model, methods=("generate",)
            )

        reg.register(name, factory)
    return reg


def build_reranker_registry(
    settings: Settings, cfg: AppConfig, recorder: ActivityRecorder | None = None
) -> ModelRegistry[Reranker]:
    reg: ModelRegistry[Reranker] = ModelRegistry("reranker", cfg.models.reranker)
    if "cross_encoder" in settings.enabled_rerankers:
        reg.register(
            "cross_encoder",
            lambda e: instrument(
                CrossEncoderReranker(
                    e.model,
                    device=settings.reranker_device,
                    cache_dir=str(settings.model_cache_dir),
                    batch_size=settings.reranker_batch_size,
                ),
                recorder,
                kind="reranker",
                provider="cross_encoder",
                model=e.model,
                methods=("score",),
            ),
        )
    return reg
