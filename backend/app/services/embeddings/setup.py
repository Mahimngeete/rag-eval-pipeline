"""Wire the real embedding providers into a registry from settings + catalog."""

from __future__ import annotations

from app.core.config import AppConfig, ModelEntry, Settings
from app.core.rate_limit import RateLimiter
from app.core.retry import RetryPolicy
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.providers.activity import ActivityRecorder, instrument

EMBED_METHODS = ("embed_documents", "embed_query")


def build_embedding_registry(
    settings: Settings, cfg: AppConfig, recorder: ActivityRecorder | None = None
) -> EmbeddingRegistry:
    registry = EmbeddingRegistry(cfg.models)
    enabled = set(settings.enabled_embedding_providers)
    cache_dir = str(settings.model_cache_dir)
    device = settings.embedding_device

    if "fastembed" in enabled:
        from app.services.embeddings.local import FastEmbedProvider

        registry.register(
            "fastembed",
            lambda e: instrument(
                FastEmbedProvider(
                    e.model,
                    e.dimension,
                    device=device,
                    cache_dir=cache_dir,
                    batch_size=settings.local_embedding_batch_size,
                    params=e.params,
                ),
                recorder,
                kind="embedding",
                provider="fastembed",
                model=e.model,
                methods=EMBED_METHODS,
            ),
        )

    if "sentence_transformers" in enabled:
        from app.services.embeddings.local import SentenceTransformersProvider

        registry.register(
            "sentence_transformers",
            lambda e: instrument(
                SentenceTransformersProvider(
                    e.model,
                    e.dimension,
                    device=device,
                    cache_dir=cache_dir,
                    batch_size=settings.local_embedding_batch_size,
                    params=e.params,
                ),
                recorder,
                kind="embedding",
                provider="sentence_transformers",
                model=e.model,
                methods=EMBED_METHODS,
            ),
        )

    if "gemini" in enabled:
        if settings.gemini_api_key is None:
            registry.register_unavailable(
                "gemini", "GEMINI_API_KEY is not set; Gemini embeddings are unavailable"
            )
        else:
            from app.services.embeddings.gemini import GeminiEmbeddingProvider

            rpm = int((cfg.presets.get("rate_limits") or {}).get("gemini", 60))
            limiter = RateLimiter(rpm, 60.0)  # shared by all Gemini embedding models
            policy = RetryPolicy(
                max_attempts=settings.max_retries,
                base_delay_s=settings.retry_base_delay_s,
                max_delay_s=settings.retry_max_delay_s,
            )
            key = settings.gemini_api_key.get_secret_value()

            def gemini_factory(e: ModelEntry) -> GeminiEmbeddingProvider:
                provider = GeminiEmbeddingProvider(
                    e.model,
                    e.dimension,
                    api_key=key,
                    params=e.params,
                    batch_size=settings.gemini_embedding_batch_size,
                    timeout_s=settings.request_timeout_s,
                    retry=policy,
                    rate_limiter=limiter,
                )
                return instrument(
                    provider,
                    recorder,
                    kind="embedding",
                    provider="gemini",
                    model=e.model,
                    methods=EMBED_METHODS,
                )

            registry.register("gemini", gemini_factory)
    return registry
