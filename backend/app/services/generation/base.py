"""Provider-independent LLM generation interface.

The Groq and Gemini implementations are in ``providers.py``. Model names always come from
configuration, never from code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None


class LLMProvider(ABC):
    provider: str
    model: str

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Return a completion. Must raise (never return empty text) on provider failure."""
