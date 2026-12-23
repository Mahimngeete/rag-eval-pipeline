"""Provider-independent embedding interface + shared validation.

Every provider must return exactly one finite vector of the declared dimension per
input, in input order. ``validate_vectors`` enforces this for all providers, so a
misbehaving API or a mis-declared model fails loudly instead of corrupting an index.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.core.errors import ProviderError, ValidationFailedError
from app.core.hashing import config_hash


@dataclass(frozen=True)
class EmbeddingSpec:
    """Identity of an embedding space. Vectors from different specs never mix."""

    provider: str
    model: str
    dimension: int
    params: dict[str, Any] = field(default_factory=dict)

    def as_config(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "dimension": self.dimension,
            "params": dict(self.params),
        }

    @property
    def config_id(self) -> str:
        return config_hash(self.as_config())


class EmbeddingProvider(ABC):
    """Embeds text. Implementations batch internally and apply retry/rate limits."""

    @property
    @abstractmethod
    def spec(self) -> EmbeddingSpec: ...

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for storage. Output order matches input order."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (some models use a different task type for queries)."""

    def warm(self) -> None:  # noqa: B027 - optional hook, no-op by default
        """Load whatever is lazy (e.g. model weights) so it is not timed as embedding."""


class EmbeddingDimensionError(ValidationFailedError):
    """A vector's length differs from the embedding space's declared dimension."""

    code = "embedding_dimension_mismatch"


class InvalidProviderResponseError(ProviderError):
    """The provider answered, but the answer is unusable (wrong count, NaN, empty...)."""

    code = "invalid_provider_response"


def validate_vectors(
    vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    expected_count: int,
    dimension: int,
    source: str,
) -> list[list[float]]:
    """Check count, dimension and finiteness; return plain float lists."""
    rows = [list(map(float, v)) for v in vectors]
    if len(rows) != expected_count:
        raise InvalidProviderResponseError(
            f"{source} returned {len(rows)} vectors for {expected_count} inputs",
            details={"expected": expected_count, "received": len(rows)},
        )
    for i, row in enumerate(rows):
        if len(row) != dimension:
            raise EmbeddingDimensionError(
                f"{source} returned a {len(row)}-dimensional vector; expected {dimension}",
                details={"index": i, "expected": dimension, "received": len(row)},
            )
        if not all(math.isfinite(x) for x in row):
            raise InvalidProviderResponseError(
                f"{source} returned non-finite values", details={"index": i}
            )
        if not any(row):
            raise InvalidProviderResponseError(
                f"{source} returned an all-zero vector", details={"index": i}
            )
    return rows


def l2_normalize(rows: list[list[float]]) -> list[list[float]]:
    m = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).tolist()


def batched(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]
