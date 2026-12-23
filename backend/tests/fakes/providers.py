"""Deterministic fake providers for CI. Never used by the running application.

* ``HashingEmbeddingProvider`` - feature-hashed bag-of-words vectors, L2-normalised.
  Texts sharing words get higher cosine similarity, so retrieval tests behave
  meaningfully without any model download or API call.
* ``ScriptedLLM`` - returns pre-programmed responses (string or callable of the
  messages) and records every call for assertions.
* ``JudgeLLM`` - fake LLM-as-judge with fixed, hand-checkable verdicts per metric.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence

from app.services.embeddings.base import EmbeddingProvider, EmbeddingSpec
from app.services.generation.base import LLMProvider, LLMResponse, Message, TokenUsage

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dimension: int = 64, model: str = "hashing-bow") -> None:
        self._spec = EmbeddingSpec(provider="fake", model=model, dimension=dimension)
        self.calls: list[int] = []  # batch sizes, to assert batching / no recomputation

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self._spec.dimension
        for tok in _TOKEN.findall(text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self._spec.dimension] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(1)
        return self._vec(text)


Responder = str | Callable[[list[Message]], str]


class ScriptedLLM(LLMProvider):
    def __init__(self, responses: Sequence[Responder] | Responder, model: str = "scripted") -> None:
        self.provider = "fake"
        self.model = model
        self._responses = list(responses) if isinstance(responses, list | tuple) else [responses]
        self.calls: list[list[Message]] = []

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        # Use responses in order; repeat the last one once exhausted.
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        r = self._responses[idx]
        text = r(messages) if callable(r) else r
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=0.0,
            usage=TokenUsage(
                input_tokens=sum(len(m.content.split()) for m in messages),
                output_tokens=len(text.split()),
            ),
        )


class RoutedLLM(LLMProvider):
    """Fake LLM that answers rewrite and answer prompts differently.

    ``answer`` / ``rewrite`` are callables of the message list returning the raw text the
    "model" emits. ``usage=None`` simulates a provider that reports no token usage.
    Every call is recorded with its messages so tests can inspect exactly what was sent.
    """

    def __init__(
        self,
        answer: Callable[[list[Message]], str],
        rewrite: Callable[[list[Message]], str] | None = None,
        *,
        model: str = "routed",
        usage: tuple[int, int] | None = (100, 20),
        latency_ms: float = 12.5,
    ) -> None:
        self.provider = "fake"
        self.model = model
        self._answer, self._rewrite = answer, rewrite
        self._usage, self._latency = usage, latency_ms
        self.calls: list[dict] = []

    def generate(self, messages, *, temperature=0.0, max_tokens=None, json_mode=False):  # noqa: ANN001, ANN201
        from app.services.rag.prompts import REWRITE_SYSTEM

        kind = "rewrite" if messages[0].content == REWRITE_SYSTEM else "answer"
        self.calls.append(
            {
                "kind": kind,
                "messages": list(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        fn = self._rewrite if kind == "rewrite" else self._answer
        if fn is None:
            raise AssertionError("unexpected rewrite call")
        text = fn(messages)
        usage = TokenUsage(*self._usage) if self._usage else TokenUsage()
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=self._latency,
            usage=usage,
            finish_reason="stop",
        )


class OverlapReranker:
    """Fake cross-encoder: score = number of query words in the text (+ tiny length tie-break)."""

    provider = "fake"

    def __init__(self, model: str = "overlap") -> None:
        self.model = model
        self.calls: list[tuple[str, int]] = []

    def warm(self) -> None:
        return None

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, len(texts)))
        q = set(_TOKEN.findall(query.lower()))
        return [float(len(q & set(_TOKEN.findall(t.lower())))) - len(t) * 1e-6 for t in texts]


JUDGE_TASKS = {
    "faithfulness": "decide whether the ANSWER is faithful",
    "answer_relevancy": "rate how directly and completely",
    "context_precision": "for EACH numbered source",
    "context_recall": "split the REFERENCE ANSWER into",
    "answer_correctness": "compare the ANSWER with the REFERENCE ANSWER",
    "citation_accuracy": "each ITEM is a sentence",
    "conflict_handling": "may contain conflicting",
}


def judge_metric(messages: list[Message]) -> str:
    prompt = messages[-1].content
    return next(m for m, marker in JUDGE_TASKS.items() if marker in prompt)


def default_verdict(metric: str, messages: list[Message]) -> str:
    """Fixed, hand-checkable verdicts (expected scores in comments)."""
    prompt = messages[-1].content
    if metric == "faithfulness":  # 1 of 2 claims supported -> 0.5
        return json.dumps(
            {
                "claims": [
                    {"claim": "a", "supported": True, "sources": [1], "reason": "stated"},
                    {"claim": "b", "supported": False, "sources": [], "reason": "not stated"},
                ],
                "explanation": "one unsupported claim",
            }
        )
    if metric == "answer_relevancy":  # score 5 -> 1.0
        return json.dumps({"score": 5, "explanation": "direct"})
    if metric == "context_precision":  # only source 1 useful -> 1.0
        n = len(re.findall(r'<source n="', prompt))
        return json.dumps(
            {
                "contexts": [
                    {"source": i, "useful": i == 1, "reason": ""} for i in range(1, n + 1)
                ],
                "explanation": "first source",
            }
        )
    if metric == "context_recall":  # 1 of 2 statements attributed -> 0.5
        return json.dumps(
            {
                "statements": [
                    {"statement": "x", "attributed": True, "source": 1},
                    {"statement": "y", "attributed": False, "source": None},
                ],
                "explanation": "half",
            }
        )
    if metric == "answer_correctness":  # tp=1 fp=1 fn=0 -> 1 / (1 + 0.5) = 0.666667
        return json.dumps({"tp": ["t"], "fp": ["f"], "fn": [], "explanation": "one extra"})
    if metric == "citation_accuracy":  # every item supported -> 1.0
        ids = [int(i) for i in re.findall(r'<item id="(\d+)"', prompt)]
        return json.dumps(
            {
                "items": [{"id": i, "supported": True, "reason": ""} for i in ids],
                "explanation": "ok",
            }
        )
    if metric == "conflict_handling":  # not acknowledged -> 0.0
        return json.dumps(
            {
                "conflict_present": True,
                "acknowledges_conflict": False,
                "explanation": "picked one version",
            }
        )
    raise AssertionError(metric)


class JudgeLLM(LLMProvider):
    """Fake judge model. ``overrides[metric]`` may return text or raise (to simulate bad
    output or provider failures); everything else uses ``default_verdict``."""

    def __init__(
        self,
        overrides: dict[str, Callable[[list[Message]], str]] | None = None,
        model: str = "judge",
        usage: tuple[int, int] | None = (50, 10),
    ) -> None:
        self.provider = "fake"
        self.model = model
        self.overrides = overrides or {}
        self._usage = usage
        self.calls: list[str] = []

    def generate(self, messages, *, temperature=0.0, max_tokens=None, json_mode=False):  # noqa: ANN001, ANN201
        metric = judge_metric(messages)
        self.calls.append(metric)
        fn = self.overrides.get(metric)
        text = fn(messages) if fn else default_verdict(metric, messages)
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=3.0,
            usage=TokenUsage(*self._usage) if self._usage else TokenUsage(),
            finish_reason="stop",
        )
