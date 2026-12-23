"""Embedding providers, validation, registry and cache - no network, no model downloads.

Gemini is exercised through an injected fake client that raises the *real* SDK error
types, so error translation is tested against the classes the SDK actually raises.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from google.genai import errors as genai_errors

from app.core.config import ModelCatalog, ModelEntry
from app.core.errors import ProviderError, ProviderNotConfiguredError, RateLimitedError
from app.core.rate_limit import RateLimiter
from app.core.retry import RetryPolicy
from app.db.session import build_engine, get_sessionmaker, init_engine
from app.services.embeddings.base import (
    EmbeddingDimensionError,
    InvalidProviderResponseError,
    validate_vectors,
)
from app.services.embeddings.cache import CachedEmbeddingProvider, EmbeddingCache
from app.services.embeddings.gemini import GeminiEmbeddingProvider
from app.services.embeddings.local import FastEmbedProvider, SentenceTransformersProvider
from app.services.embeddings.registry import EmbeddingRegistry
from tests.fakes.providers import HashingEmbeddingProvider

# --------------------------------------------------------------------- validation


def test_validate_vectors_rejects_bad_output():
    ok = validate_vectors(np.ones((2, 3)), expected_count=2, dimension=3, source="t")
    assert ok == [[1.0, 1.0, 1.0]] * 2
    with pytest.raises(InvalidProviderResponseError, match="1 vectors for 2"):
        validate_vectors([[1, 2, 3]], expected_count=2, dimension=3, source="t")
    with pytest.raises(EmbeddingDimensionError) as e:
        validate_vectors([[1, 2]], expected_count=1, dimension=3, source="t")
    assert e.value.code == "embedding_dimension_mismatch"
    with pytest.raises(InvalidProviderResponseError, match="non-finite"):
        validate_vectors([[1, math.nan, 3]], expected_count=1, dimension=3, source="t")
    with pytest.raises(InvalidProviderResponseError, match="non-finite"):
        validate_vectors([[1, math.inf, 3]], expected_count=1, dimension=3, source="t")
    with pytest.raises(InvalidProviderResponseError, match="all-zero"):
        validate_vectors([[0, 0, 0]], expected_count=1, dimension=3, source="t")


# --------------------------------------------------------------------- gemini


def _api_error(code: int, headers: dict | None = None) -> genai_errors.APIError:
    req = httpx.Request("POST", "https://example.invalid/embed")
    resp = httpx.Response(code, headers=headers or {}, request=req)
    body = {"error": {"code": code, "message": f"HTTP {code} from fake", "status": "X"}}
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, body, resp)


class FakeGeminiClient:
    """Scripted ``client.models.embed_content``: each step is an exception, a callable
    of the request contents, or None (= well-formed response)."""

    def __init__(self, dimension: int, script: list | None = None) -> None:
        self.dimension = dimension
        self.script = list(script or [])
        self.requests: list[dict] = []
        self.models = SimpleNamespace(embed_content=self._embed)

    def _good(self, contents: list[str]) -> SimpleNamespace:
        vecs = [[float(i + 1)] + [0.5] * (self.dimension - 1) for i in range(len(contents))]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vecs])

    def _embed(self, *, model, contents, config):  # noqa: ANN001, ANN202
        self.requests.append(
            {
                "model": model,
                "contents": list(contents),
                "task_type": config.task_type,
                "dim": config.output_dimensionality,
            }
        )
        step = self.script.pop(0) if self.script else None
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step(contents)
        return self._good(contents)


def _gemini(client, *, dimension=8, batch_size=100, attempts=3, limiter=None, sleeps=None):
    return GeminiEmbeddingProvider(
        "gemini-embedding-001",
        dimension,
        api_key=None,
        client=client,
        params={"output_dimensionality": dimension},
        batch_size=batch_size,
        retry=RetryPolicy(max_attempts=attempts, base_delay_s=0.01, max_delay_s=5),
        rate_limiter=limiter,
        sleep=(sleeps.append if sleeps is not None else lambda _s: None),
    )


def test_gemini_happy_path_task_types_dimension_and_normalisation():
    client = FakeGeminiClient(8)
    p = _gemini(client)
    docs = p.embed_documents(["a", "b"])
    q = p.embed_query("q")
    assert len(docs) == 2 and len(q) == 8
    assert all(abs(np.linalg.norm(v) - 1) < 1e-9 for v in [*docs, q])  # L2-normalised
    assert [r["task_type"] for r in client.requests] == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    assert client.requests[0]["dim"] == 8 and client.requests[0]["model"] == "gemini-embedding-001"
    assert p.embed_documents([]) == [] and len(client.requests) == 2  # no call for nothing


def test_gemini_batches_requests():
    client = FakeGeminiClient(4)
    out = _gemini(client, dimension=4, batch_size=3).embed_documents([f"t{i}" for i in range(7)])
    assert len(out) == 7
    assert [len(r["contents"]) for r in client.requests] == [3, 3, 1]


def test_gemini_429_retries_and_honours_retry_after():
    client = FakeGeminiClient(4, [_api_error(429, {"retry-after": "2"}), None])
    sleeps: list[float] = []
    assert len(_gemini(client, dimension=4, sleeps=sleeps).embed_documents(["x"])) == 1
    assert sleeps == [2.0] and len(client.requests) == 2


def test_gemini_rate_limited_after_all_attempts():
    client = FakeGeminiClient(4, [_api_error(429)] * 3)
    with pytest.raises(RateLimitedError) as e:
        _gemini(client, dimension=4, attempts=3).embed_documents(["x"])
    assert e.value.status_code == 429 and len(client.requests) == 3


@pytest.mark.parametrize(
    "failure",
    [
        _api_error(503),
        _api_error(500),
        httpx.ReadTimeout("read timed out"),
        TimeoutError("timed out"),
        httpx.ConnectError("refused"),
    ],
)
def test_gemini_transient_failures_are_retried(failure):
    client = FakeGeminiClient(4, [failure, None])
    assert len(_gemini(client, dimension=4).embed_documents(["x"])) == 1
    assert len(client.requests) == 2


def test_gemini_persistent_timeout_becomes_provider_error():
    client = FakeGeminiClient(4, [httpx.ReadTimeout("slow")] * 3)
    with pytest.raises(ProviderError) as e:
        _gemini(client, dimension=4).embed_documents(["x"])
    assert (
        not isinstance(e.value, RateLimitedError) and "timed out" in e.value.details["last_error"]
    )


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "provider_bad_request"),
        (401, "provider_auth_error"),
        (403, "provider_auth_error"),
        (404, "model_not_found"),
    ],
)
def test_gemini_permanent_errors_are_not_retried(status, code):
    client = FakeGeminiClient(4, [_api_error(status), None])
    with pytest.raises(ProviderError) as e:
        _gemini(client, dimension=4).embed_documents(["x"])
    assert e.value.code == code and len(client.requests) == 1


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (lambda c: SimpleNamespace(embeddings=[]), "no embeddings"),
        (lambda c: SimpleNamespace(embeddings=None), "no embeddings"),
        (
            lambda c: SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 4)]),
            "1 vectors for 2",
        ),
        (
            lambda c: SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0] * 3)] * 2),
            "3-dimensional",
        ),
        (
            lambda c: SimpleNamespace(embeddings=[SimpleNamespace(values=[math.nan] * 4)] * 2),
            "non-finite",
        ),
        (lambda c: SimpleNamespace(embeddings=[SimpleNamespace(values=None)] * 2), "0-dimensional"),
    ],
)
def test_gemini_invalid_responses_fail_loudly(response, error):
    client = FakeGeminiClient(4, [response])
    with pytest.raises((InvalidProviderResponseError, EmbeddingDimensionError), match=error):
        _gemini(client, dimension=4).embed_documents(["a", "b"])
    assert len(client.requests) == 1  # a malformed answer is not retried


def test_gemini_uses_rate_limiter_per_batch():
    now = [0.0]
    waits: list[float] = []

    def sleep(s: float) -> None:
        waits.append(s)
        now[0] += s

    limiter = RateLimiter(2, 60.0, clock=lambda: now[0], sleep=sleep)
    client = FakeGeminiClient(4)
    _gemini(client, dimension=4, batch_size=1, limiter=limiter).embed_documents(["a", "b", "c"])
    assert len(client.requests) == 3
    assert waits == [60.0]  # third request waited for the window instead of hitting a 429


def test_gemini_requires_key():
    with pytest.raises(ProviderNotConfiguredError, match="GEMINI_API_KEY"):
        GeminiEmbeddingProvider("gemini-embedding-001", 768, api_key=None)


# --------------------------------------------------------------------- local models


class FakeSTModel:
    def __init__(self, dim: int, out_dim: int | None = None) -> None:
        self.dim, self.out_dim, self.prompts = dim, out_dim or dim, []

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, *, prompt=None, **_kw):  # noqa: ANN001, ANN201
        self.prompts.append(prompt)
        return np.ones((len(texts), self.out_dim))


class FakeFastEmbedModel:
    def __init__(self, dim: int, n_out: int | None = None) -> None:
        self.dim, self.n_out, self.calls = dim, n_out, []

    def passage_embed(self, texts, batch_size=32):  # noqa: ANN001, ANN201
        self.calls.append(("passage", len(texts)))
        return (np.ones(self.dim) * (i + 1) for i in range(self.n_out or len(texts)))

    def query_embed(self, texts):  # noqa: ANN001, ANN201
        self.calls.append(("query", len(texts)))
        return (np.ones(self.dim) for _ in texts)


def test_fastembed_uses_passage_and_query_paths_and_normalises():
    m = FakeFastEmbedModel(4)
    p = FastEmbedProvider("BAAI/bge-small-en-v1.5", 4, model_obj=m)
    docs = p.embed_documents(["a", "b"])
    q = p.embed_query("q")
    assert m.calls == [("passage", 2), ("query", 1)]
    assert all(abs(np.linalg.norm(v) - 1) < 1e-9 for v in [*docs, q])
    assert p.spec.provider == "fastembed" and p.spec.model == "BAAI/bge-small-en-v1.5"


def test_local_provider_wrong_dimension_or_count_is_rejected():
    with pytest.raises(EmbeddingDimensionError):
        FastEmbedProvider("m", 8, model_obj=FakeFastEmbedModel(4)).embed_documents(["a"])
    with pytest.raises(InvalidProviderResponseError):
        FastEmbedProvider("m", 4, model_obj=FakeFastEmbedModel(4, n_out=1)).embed_documents(
            ["a", "b"]
        )
    with pytest.raises(EmbeddingDimensionError):
        SentenceTransformersProvider("m", 4, model_obj=FakeSTModel(4, out_dim=5)).embed_query("a")


def test_sentence_transformers_prompts_from_params():
    m = FakeSTModel(4)
    p = SentenceTransformersProvider(
        "m", 4, model_obj=m, params={"query_prompt": "query: ", "document_prompt": "passage: "}
    )
    p.embed_documents(["a"])
    p.embed_query("b")
    assert m.prompts == ["passage: ", "query: "]


def test_cuda_requested_but_unavailable_is_an_error_not_a_fallback():
    import torch

    if torch.cuda.is_available():  # pragma: no cover - CPU-only CI
        pytest.skip("CUDA available")
    p = SentenceTransformersProvider("sentence-transformers/all-MiniLM-L6-v2", 384, device="cuda")
    with pytest.raises(ProviderNotConfiguredError) as e:
        p.embed_query("x")
    assert e.value.code == "device_unavailable"

    import onnxruntime

    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        f = FastEmbedProvider("BAAI/bge-small-en-v1.5", 384, device="cuda")
        with pytest.raises(ProviderNotConfiguredError) as e:
            f.embed_query("x")
        assert e.value.code == "device_unavailable"


def test_fastembed_unknown_model_or_wrong_declared_dimension_never_substitutes():
    with pytest.raises(ProviderNotConfiguredError) as e:
        FastEmbedProvider("not-a-real/model", 384).embed_query("x")
    assert e.value.code == "model_not_supported"
    with pytest.raises(EmbeddingDimensionError, match="produces 384"):
        FastEmbedProvider("BAAI/bge-small-en-v1.5", 512).embed_query("x")


def test_sentence_transformers_load_failure_is_reported(monkeypatch):
    import sentence_transformers

    def boom(*_a, **_k):  # noqa: ANN202
        raise OSError("model not found on hub")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", boom)
    with pytest.raises(ProviderError) as e:
        SentenceTransformersProvider("nope/model", 384).embed_query("x")
    assert e.value.code == "model_load_failed" and "nope/model" in e.value.message


# --------------------------------------------------------------------- registry


def _catalog() -> ModelCatalog:
    return ModelCatalog(
        embedding=[
            ModelEntry(provider="fake", model="m1", dimension=16),
            ModelEntry(provider="fake", model="nodim"),
            ModelEntry(provider="gemini", model="gemini-embedding-001", dimension=768),
        ]
    )


def test_registry_resolves_only_catalogued_models():
    reg = EmbeddingRegistry(_catalog())
    reg.register("fake", lambda e: HashingEmbeddingProvider(e.dimension, model=e.model))
    p = reg.get("fake", "m1")
    assert p.spec.dimension == 16 and reg.get("fake", "m1") is p  # instance cached
    with pytest.raises(ProviderNotConfiguredError) as e:
        reg.get("fake", "m2")
    assert e.value.code == "embedding_model_unknown"
    with pytest.raises(ProviderNotConfiguredError) as e:
        reg.get("fake", "nodim")
    assert e.value.code == "embedding_model_misconfigured"


def test_registry_unavailable_provider_reports_reason():
    reg = EmbeddingRegistry(_catalog())
    reg.register_unavailable("gemini", "GEMINI_API_KEY is not set")
    with pytest.raises(ProviderNotConfiguredError, match="GEMINI_API_KEY") as e:
        reg.get("gemini", "gemini-embedding-001")
    assert e.value.code == "embedding_provider_unavailable"
    with pytest.raises(ProviderNotConfiguredError) as e:
        reg.get("missing", "x")
    assert e.value.code == "embedding_provider_unavailable"
    status = {s["provider"]: s for s in reg.status()}
    assert (
        status["gemini"]["available"] is False and status["gemini"]["models"][0]["dimension"] == 768
    )
    assert reg.providers == []


def test_registry_refuses_factory_that_substitutes_model():
    reg = EmbeddingRegistry(_catalog())
    reg.register("fake", lambda e: HashingEmbeddingProvider(16, model="something-else"))
    with pytest.raises(RuntimeError, match="different model"):
        reg.get("fake", "m1")


# --------------------------------------------------------------------- cache


@pytest.fixture
def cache(tmp_path) -> EmbeddingCache:
    from app.db.migrate import upgrade_to_head

    url = f"sqlite:///{(tmp_path / 'c.db').as_posix()}"
    build_engine(url).dispose()
    upgrade_to_head(url)
    init_engine(url)
    return EmbeddingCache(get_sessionmaker())


def test_cache_dedupes_and_serves_repeats_without_provider_calls(cache):
    inner = HashingEmbeddingProvider(32)
    p = CachedEmbeddingProvider(inner, cache)
    first = p.embed_documents(["alpha beta", "gamma", "alpha beta"])
    assert inner.calls == [2]  # duplicate text embedded once
    assert (p.last_stats.hits, p.last_stats.misses) == (1, 2)
    again = p.embed_documents(["gamma", "alpha beta", "delta"])
    assert inner.calls == [2, 1]  # only "delta" is new
    assert np.allclose(again[1], first[0]) and np.allclose(again[0], first[1])
    p.embed_documents(["gamma"])
    assert inner.calls == [2, 1] and p.last_stats.hits == 1


def test_cache_never_shares_vectors_across_models_or_kinds(cache):
    a = HashingEmbeddingProvider(32, model="a")
    b = HashingEmbeddingProvider(32, model="b")
    CachedEmbeddingProvider(a, cache).embed_documents(["shared text"])
    CachedEmbeddingProvider(b, cache).embed_documents(["shared text"])
    assert a.calls == [1] and b.calls == [1]  # different config id -> separate entries
    pa = CachedEmbeddingProvider(a, cache)
    pa.embed_query("shared text")
    assert a.calls == [1, 1]  # query kind is cached separately from documents
    pa.embed_query("shared text")
    assert a.calls == [1, 1]


class SlowLoading(HashingEmbeddingProvider):
    def __init__(self) -> None:
        super().__init__(32)
        self.loaded = 0

    def warm(self) -> None:
        if not self.loaded:
            import time

            time.sleep(0.05)
        self.loaded += 1


def test_cache_times_model_loading_separately_and_skips_it_when_all_cached(cache):
    inner = SlowLoading()
    p = CachedEmbeddingProvider(inner, cache)
    p.embed_documents(["one", "two"])
    assert inner.loaded == 1 and p.last_stats.load_ms >= 40
    p.embed_documents(["one", "two"])
    assert inner.loaded == 1 and p.last_stats.load_ms == 0  # all hits: model never touched
