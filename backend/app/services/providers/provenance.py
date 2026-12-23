"""Where results came from: real provider implementations or fakes/demonstration doubles.

A run is "real" only when every model it used (embedding, reranker, generator, judge) was
served by one of the application's real provider implementations. This is decided from the
provider *instances* at run start and stored with the run, so a fake registered under any
name (e.g. an inspection echo model) is never presented as real model performance.

Runs recorded before provenance tracking carry no record; they are classified from provider
names and marked ``inferred``.
"""

from __future__ import annotations

from typing import Any

REAL_IMPLEMENTATION_MODULES = {
    "app.services.generation.providers",
    "app.services.embeddings.local",
    "app.services.embeddings.gemini",
    "app.services.retrieval.rerank",
}
REAL_PROVIDER_NAMES = {
    "llm": {"groq", "gemini"},
    "embedding": {"fastembed", "sentence_transformers", "gemini"},
    "reranker": {"cross_encoder"},
}


def is_real_instance(obj: Any) -> bool:
    inner = getattr(obj, "inner", None)  # CachedEmbeddingProvider wraps the real provider
    if inner is not None:
        obj = inner
    return type(obj).__module__ in REAL_IMPLEMENTATION_MODULES


def components(configuration: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """(role, kind, provider, model) of every model a configuration uses."""
    out = []
    idx = configuration.get("index") or {}
    if idx.get("embedding_provider"):
        out.append(("embedding", "embedding", idx["embedding_provider"], idx["embedding_model"]))
    rr = (configuration.get("retrieval") or {}).get("rerank") or {}
    if rr.get("enabled") and rr.get("provider"):
        out.append(("reranker", "reranker", rr["provider"], rr["model"]))
    gen = configuration.get("generation")
    if gen:
        out.append(("generator", "llm", gen["provider"], gen["model"]))
    judge = configuration.get("judge")
    if judge:
        out.append(("judge", "llm", judge["provider"], judge["model"]))
    return out


def run_provenance(configuration: dict[str, Any], resolve: Any) -> dict[str, Any]:
    """Provenance from the live provider instances; ``resolve(kind, provider, model)``."""
    parts = []
    for role, kind, provider, model in components(configuration):
        try:
            real = is_real_instance(resolve(kind, provider, model))
        except Exception:  # noqa: BLE001 - unavailable now; preflight reports it
            real = False
        parts.append({"role": role, "ref": f"{provider}/{model}", "real": real})
    return {"real": all(p["real"] for p in parts), "components": parts, "inferred": False}


def provenance_of(environment: dict[str, Any] | None, configuration: dict[str, Any]) -> dict:
    recorded = (environment or {}).get("provenance")
    if recorded:
        return recorded
    parts = [
        {"role": role, "ref": f"{p}/{m}", "real": p in REAL_PROVIDER_NAMES.get(kind, set())}
        for role, kind, p, m in components(configuration)
    ]
    return {"real": all(x["real"] for x in parts), "components": parts, "inferred": True}
