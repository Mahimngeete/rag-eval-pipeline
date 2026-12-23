"""Local embedding providers: FastEmbed (ONNX) and Sentence Transformers (PyTorch).

Both:
* load the model lazily (first use) and only the model that was requested - an
  unknown or unloadable model is an error, never a substitution;
* run on the configured device (``cpu`` default). Requesting ``cuda`` when it is not
  available is an error - we never silently fall back to another device;
* verify the model's real output dimension against the catalog's declared dimension.
"""

from __future__ import annotations

import threading
from typing import Any

import structlog

from app.core.errors import ProviderError, ProviderNotConfiguredError
from app.services.embeddings.base import (
    EmbeddingDimensionError,
    EmbeddingProvider,
    EmbeddingSpec,
    l2_normalize,
    validate_vectors,
)

log = structlog.get_logger(__name__)


def _ensure_device(device: str, available: bool, what: str) -> None:
    if device not in ("cpu", "cuda"):
        raise ProviderNotConfiguredError(f"Unsupported device '{device}' (use cpu or cuda)")
    if device == "cuda" and not available:
        raise ProviderNotConfiguredError(
            f"CUDA was requested for {what}, but CUDA is not available in this environment",
            code="device_unavailable",
            details={"device": device},
        )


class _LazyModelProvider(EmbeddingProvider):
    provider_name = ""

    def __init__(
        self,
        model: str,
        dimension: int,
        *,
        device: str = "cpu",
        cache_dir: str | None = None,
        batch_size: int = 32,
        params: dict[str, Any] | None = None,
        model_obj: Any = None,  # injected in tests
    ) -> None:
        self._spec = EmbeddingSpec(self.provider_name, model, dimension, dict(params or {}))
        self.device = device
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._model = model_obj
        self._lock = threading.Lock()

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    @property
    def label(self) -> str:
        return f"{self.provider_name}/{self._spec.model}"

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    self._model = self._load()
                except (ProviderError, ProviderNotConfiguredError, EmbeddingDimensionError):
                    raise
                except Exception as exc:
                    raise ProviderError(
                        f"Could not load embedding model {self.label}: {exc}",
                        code="model_load_failed",
                        details={"provider": self.provider_name, "model": self._spec.model},
                    ) from exc
                log.info("embedding_model_loaded", model=self.label, device=self.device)
            return self._model

    def warm(self) -> None:
        self._get_model()

    def _load(self) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError

    def _finish(self, raw: Any, n: int) -> list[list[float]]:
        rows = validate_vectors(
            raw, expected_count=n, dimension=self._spec.dimension, source=self.label
        )
        return l2_normalize(rows)


class FastEmbedProvider(_LazyModelProvider):
    provider_name = "fastembed"

    def _load(self) -> Any:
        import onnxruntime
        from fastembed import TextEmbedding

        cuda_ok = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
        _ensure_device(self.device, cuda_ok, "FastEmbed")
        supported = {m["model"]: m for m in TextEmbedding.list_supported_models()}
        info = supported.get(self._spec.model)
        if info is None:
            raise ProviderNotConfiguredError(
                f"FastEmbed does not support model '{self._spec.model}'",
                code="model_not_supported",
            )
        if info.get("dim") != self._spec.dimension:
            raise EmbeddingDimensionError(
                f"Catalog declares {self._spec.dimension} dimensions for {self.label}, "
                f"but the model produces {info.get('dim')}",
            )
        return TextEmbedding(
            model_name=self._spec.model,
            cache_dir=self.cache_dir,
            cuda=self.device == "cuda",  # explicit: FastEmbed defaults to AUTO
            providers=[
                "CUDAExecutionProvider" if self.device == "cuda" else "CPUExecutionProvider"
            ],
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        raw = list(self._get_model().passage_embed(texts, batch_size=self.batch_size))
        return self._finish(raw, len(texts))

    def embed_query(self, text: str) -> list[float]:
        raw = list(self._get_model().query_embed([text]))
        return self._finish(raw, 1)[0]


class SentenceTransformersProvider(_LazyModelProvider):
    """``params`` may set ``query_prompt`` / ``document_prompt`` (e.g. for E5/BGE)."""

    provider_name = "sentence_transformers"

    def _load(self) -> Any:
        import torch
        from sentence_transformers import SentenceTransformer

        _ensure_device(self.device, torch.cuda.is_available(), "Sentence Transformers")
        model = SentenceTransformer(
            self._spec.model, device=self.device, cache_folder=self.cache_dir
        )
        actual = model.get_embedding_dimension()
        if actual != self._spec.dimension:
            raise EmbeddingDimensionError(
                f"Catalog declares {self._spec.dimension} dimensions for {self.label}, "
                f"but the model produces {actual}",
            )
        return model

    def _encode(self, texts: list[str], prompt: str | None) -> list[list[float]]:
        raw = self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            prompt=prompt or None,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return self._finish(raw, len(texts))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(texts, self._spec.params.get("document_prompt"))

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text], self._spec.params.get("query_prompt"))[0]
