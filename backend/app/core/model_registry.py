"""Catalog-backed registry for LLMs and rerankers.

Same rules as the embedding registry: only ``(provider, model)`` pairs listed in the
catalog resolve; a provider can be registered as unavailable with a reason; resolving
an unknown or unavailable model raises - it is never replaced by another model.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import ModelEntry
from app.core.errors import ProviderNotConfiguredError


@dataclass
class _Reg[T]:
    factory: Callable[[ModelEntry], T] | None
    reason: str | None
    require_catalog: bool


class ModelRegistry[T]:
    def __init__(self, kind: str, entries: list[ModelEntry]) -> None:
        self.kind = kind  # "llm" | "reranker" (used in error codes / messages)
        self._entries = list(entries)
        self._regs: dict[str, _Reg[T]] = {}
        self._instances: dict[tuple[str, str], T] = {}
        self._lock = threading.Lock()

    def register(
        self, provider: str, factory: Callable[[ModelEntry], T], *, require_catalog: bool = True
    ) -> None:
        self._regs[provider] = _Reg(factory, None, require_catalog)
        self._instances = {k: v for k, v in self._instances.items() if k[0] != provider}

    def register_unavailable(self, provider: str, reason: str) -> None:
        self._regs[provider] = _Reg(None, reason, True)

    @property
    def providers(self) -> list[str]:
        return sorted(p for p, r in self._regs.items() if r.factory is not None)

    def is_available(self, provider: str, model: str) -> bool:
        reg = self._regs.get(provider)
        if reg is None or reg.factory is None:
            return False
        return not reg.require_catalog or self._entry(provider, model) is not None

    def is_known(self, provider: str, model: str) -> bool:
        """In the catalog, or served by a registered provider that does not need one.

        Unlike ``is_available`` this ignores missing API keys: an experiment can be defined
        before its provider is configured (it fails clearly when run).
        """
        if self._entry(provider, model) is not None:
            return True
        reg = self._regs.get(provider)
        return reg is not None and reg.factory is not None and not reg.require_catalog

    def status(self) -> list[dict]:
        names = sorted(set(self._regs) | {e.provider for e in self._entries})
        out = []
        for name in names:
            reg = self._regs.get(name)
            available = reg is not None and reg.factory is not None
            reason = reg.reason if reg else "provider is not enabled on this server"
            out.append(
                {
                    "provider": name,
                    "available": available,
                    "reason": None if available else reason,
                    "models": [
                        {"model": e.model, "label": e.label}
                        for e in self._entries
                        if e.provider == name
                    ],
                }
            )
        return out

    def _entry(self, provider: str, model: str) -> ModelEntry | None:
        return next((e for e in self._entries if e.provider == provider and e.model == model), None)

    def get(self, provider: str, model: str) -> T:
        key = (provider, model)
        with self._lock:
            if key in self._instances:
                return self._instances[key]
            reg = self._regs.get(provider)
            if reg is None or reg.factory is None:
                raise ProviderNotConfiguredError(
                    (reg.reason if reg and reg.reason else None)
                    or f"{self.kind} provider '{provider}' is not available",
                    code=f"{self.kind}_provider_unavailable",
                    details={"provider": provider, "model": model, "available": self.providers},
                )
            entry = self._entry(provider, model)
            if entry is None and reg.require_catalog:
                raise ProviderNotConfiguredError(
                    f"{self.kind} model '{provider}/{model}' is not in configs/models.yaml",
                    code=f"{self.kind}_model_unknown",
                    details={"provider": provider, "model": model},
                )
            instance = reg.factory(entry or ModelEntry(provider=provider, model=model))
            if getattr(instance, "model", model) != model:
                raise RuntimeError(f"{self.kind} factory returned a different model than requested")
            self._instances[key] = instance
            return instance


def split_ref(ref: str | None) -> tuple[str, str] | None:
    """'provider/model/with/slashes' -> ('provider', 'model/with/slashes')."""
    if not ref or "/" not in ref:
        return None
    provider, model = ref.split("/", 1)
    return provider, model
