"""Resolves ``(provider, model)`` to an :class:`EmbeddingProvider` instance.

Rules:
* Only models listed in ``configs/models.yaml`` (with a declared dimension) can be
  resolved for catalogued providers. An unknown model is an error - never replaced by
  another model.
* Providers can be registered as unavailable with a reason (e.g. missing API key);
  resolving them raises with that reason.
* Instances are cached (models are expensive to load) and wrapped with the embedding
  cache when one is attached.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import ModelCatalog, ModelEntry
from app.core.errors import ProviderNotConfiguredError
from app.services.embeddings.base import EmbeddingProvider
from app.services.embeddings.cache import CachedEmbeddingProvider, EmbeddingCache

EmbeddingFactory = Callable[[ModelEntry], EmbeddingProvider]


@dataclass
class _Registration:
    factory: EmbeddingFactory | None
    reason: str | None
    require_catalog: bool


class EmbeddingRegistry:
    def __init__(self, catalog: ModelCatalog | None = None) -> None:
        self._catalog = catalog
        self._regs: dict[str, _Registration] = {}
        self._instances: dict[tuple[str, str], EmbeddingProvider] = {}
        self._cache: EmbeddingCache | None = None
        self._lock = threading.Lock()

    def register(
        self, provider: str, factory: EmbeddingFactory, *, require_catalog: bool = True
    ) -> None:
        self._regs[provider] = _Registration(factory, None, require_catalog)

    def register_unavailable(self, provider: str, reason: str) -> None:
        self._regs[provider] = _Registration(None, reason, True)

    def attach_cache(self, cache: EmbeddingCache | None) -> None:
        self._cache = cache

    @property
    def providers(self) -> list[str]:
        """Providers that can actually be used."""
        return sorted(p for p, r in self._regs.items() if r.factory is not None)

    def status(self) -> list[dict]:
        out = []
        for name, reg in sorted(self._regs.items()):
            models = [
                m for m in (self._catalog.embedding if self._catalog else []) if m.provider == name
            ]
            out.append(
                {
                    "provider": name,
                    "available": reg.factory is not None,
                    "reason": reg.reason,
                    "models": [
                        {"model": m.model, "dimension": m.dimension, "label": m.label}
                        for m in models
                    ],
                }
            )
        return out

    def _catalog_entry(self, provider: str, model: str) -> ModelEntry | None:
        if self._catalog is None:
            return None
        return next(
            (m for m in self._catalog.embedding if m.provider == provider and m.model == model),
            None,
        )

    def get(self, provider: str, model: str) -> EmbeddingProvider:
        key = (provider, model)
        with self._lock:
            if key in self._instances:
                return self._instances[key]
            reg = self._regs.get(provider)
            if reg is None or reg.factory is None:
                raise ProviderNotConfiguredError(
                    reg.reason
                    if reg and reg.reason
                    else f"Embedding provider '{provider}' is not available",
                    code="embedding_provider_unavailable",
                    details={"provider": provider, "model": model, "available": self.providers},
                )
            entry = self._catalog_entry(provider, model)
            if reg.require_catalog:
                if entry is None:
                    raise ProviderNotConfiguredError(
                        f"Embedding model '{provider}/{model}' is not in the model catalog "
                        "(configs/models.yaml)",
                        code="embedding_model_unknown",
                        details={"provider": provider, "model": model},
                    )
                if not entry.dimension:
                    raise ProviderNotConfiguredError(
                        f"Catalog entry '{provider}/{model}' has no dimension declared",
                        code="embedding_model_misconfigured",
                    )
            instance = reg.factory(entry or ModelEntry(provider=provider, model=model))
            if instance.spec.model != model or instance.spec.provider != provider:
                raise RuntimeError("embedding factory returned a different model than requested")
            if self._cache is not None:
                instance = CachedEmbeddingProvider(instance, self._cache)
            self._instances[key] = instance
            return instance
