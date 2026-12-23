"""Cross-encoder reranking (Sentence Transformers ``CrossEncoder``).

Scores are the model's raw relevance outputs (logits for MS MARCO models; higher = more
relevant). They are only comparable within one query and one model.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from typing import Any

import structlog

from app.core.errors import ProviderError
from app.services.embeddings.base import InvalidProviderResponseError
from app.services.embeddings.local import _ensure_device

log = structlog.get_logger(__name__)


class Reranker(ABC):
    provider: str
    model: str

    @abstractmethod
    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, in input order."""

    def warm(self) -> None:  # noqa: B027
        """Load lazy resources so loading is not timed as reranking."""


def validate_scores(scores: Any, n: int, source: str) -> list[float]:
    out = [float(s) for s in scores]
    if len(out) != n:
        raise InvalidProviderResponseError(f"{source} returned {len(out)} scores for {n} texts")
    if not all(math.isfinite(s) for s in out):
        raise InvalidProviderResponseError(f"{source} returned non-finite scores")
    return out


class CrossEncoderReranker(Reranker):
    provider = "cross_encoder"

    def __init__(
        self,
        model: str,
        *,
        device: str = "cpu",
        cache_dir: str | None = None,
        batch_size: int = 32,
        model_obj: Any = None,
    ) -> None:
        self.model = model
        self.device = device
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self._model = model_obj
        self._lock = threading.Lock()

    def warm(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch

            _ensure_device(self.device, torch.cuda.is_available(), "the cross-encoder")
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self.model, device=self.device, cache_folder=self.cache_dir
                )
            except Exception as exc:
                raise ProviderError(
                    f"Could not load reranker {self.model}: {exc}",
                    code="model_load_failed",
                    details={"provider": self.provider, "model": self.model},
                ) from exc
            log.info("reranker_loaded", model=self.model, device=self.device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        self.warm()
        raw = self._model.predict(
            [(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False
        )
        return validate_scores(raw, len(texts), f"reranker {self.model}")
