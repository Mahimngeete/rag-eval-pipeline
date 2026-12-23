"""Validated, serialisable parameters for each chunking strategy.

The resolved params (defaults from configs/presets.yaml merged with overrides) are
hashed together with the strategy name and cleaning version into the chunking
config ID, making every chunk set reproducible.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _RecursiveParams(_Base):
    chunk_size: int
    chunk_overlap: int
    separators: list[str] = Field(default_factory=lambda: list(DEFAULT_SEPARATORS))

    @model_validator(mode="after")
    def _overlap_smaller_than_size(self) -> _RecursiveParams:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if not self.separators:
            raise ValueError("separators must not be empty")
        return self


class FixedParams(_RecursiveParams):
    chunk_size: int = Field(800, ge=50, le=8000)
    chunk_overlap: int = Field(120, ge=0, le=4000)


class LargeParams(_RecursiveParams):
    chunk_size: int = Field(2500, ge=500, le=20000)
    chunk_overlap: int = Field(300, ge=0, le=10000)


class EmbeddingRef(_Base):
    provider: str
    model: str


class SemanticParams(_Base):
    """Boundaries where consecutive-sentence embedding distance exceeds a threshold."""

    embedding: EmbeddingRef
    breakpoint_threshold_type: Literal["percentile", "standard_deviation", "interquartile"] = (
        "percentile"
    )
    # percentile: 0-100; standard_deviation / interquartile: multiplier
    breakpoint_threshold_amount: float = Field(90, ge=0)
    buffer_size: int = Field(1, ge=0, le=5)  # neighbouring sentences included per embedding
    min_chunk_chars: int = Field(200, ge=0, le=5000)
    max_chunk_chars: int = Field(3000, ge=200, le=20000)

    @model_validator(mode="after")
    def _check(self) -> SemanticParams:
        if (
            self.breakpoint_threshold_type == "percentile"
            and self.breakpoint_threshold_amount > 100
        ):
            raise ValueError("percentile threshold must be between 0 and 100")
        if self.min_chunk_chars >= self.max_chunk_chars:
            raise ValueError("min_chunk_chars must be smaller than max_chunk_chars")
        return self


Strategy = Literal["fixed", "large", "semantic"]
PARAM_MODELS: dict[str, type[_Base]] = {
    "fixed": FixedParams,
    "large": LargeParams,
    "semantic": SemanticParams,
}


def resolve_params(
    strategy: str,
    overrides: dict[str, Any] | None,
    presets: dict[str, Any],
    default_embedding: str | None = None,
) -> _Base:
    """Merge preset defaults with user overrides and validate."""
    if strategy not in PARAM_MODELS:
        raise ValueError(f"Unknown chunking strategy {strategy!r}")
    merged: dict[str, Any] = dict(presets.get("chunking", {}).get(strategy, {}) or {})
    merged.update(overrides or {})
    if strategy == "semantic" and "embedding" not in merged and default_embedding:
        provider, _, model = default_embedding.partition("/")
        merged["embedding"] = {"provider": provider, "model": model}
    return PARAM_MODELS[strategy].model_validate(merged)
