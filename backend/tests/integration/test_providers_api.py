"""Provider status keeps three facts apart: key configured, reachable (explicit connection
check) and live-verified (a real request completed). Fakes can never become verified."""

from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import sessionmaker

from app.core.retry import RetryPolicy
from app.db.base import utcnow
from app.db.models.settings import ProviderActivity
from app.services.embeddings.cache import CachedEmbeddingProvider
from app.services.generation.base import LLMProvider, LLMResponse, Message
from app.services.generation.providers import GroqLLM
from app.services.providers.activity import ActivityRecorder, instrument, sanitize
from app.services.providers.check import classify
from app.services.providers.provenance import is_real_instance, provenance_of
from tests.fakes.providers import HashingEmbeddingProvider, JudgeLLM
from tests.unit.test_llm_providers import FakeGroq, groq_status

KEY = "gsk_test_SECRET_key_789"


class EchoLLM(LLMProvider):
    provider = "groq"  # pretends to be Groq; it is not the real implementation

    def __init__(self, model: str) -> None:
        self.model = model

    def generate(self, messages, **kw):  # noqa: ANN001, ANN003, ANN201
        return LLMResponse(text="echo", provider="groq", model=self.model, latency_ms=0.1)


@pytest.fixture
def keyed(settings):
    return settings.model_copy(update={"groq_api_key": SecretStr(KEY)})


def client_for(settings) -> TestClient:  # noqa: ANN001
    from app.main import create_app

    return TestClient(create_app(settings))


def by_model(body, provider, model):  # noqa: ANN001, ANN201
    return next(m for m in body["models"] if (m["provider"], m["model"]) == (provider, model))


def test_status_without_keys(settings):
    with client_for(settings) as c:
        body = c.get("/api/providers").json()
        groq = next(p for p in body["providers"] if p["provider"] == "groq")
        assert groq["key_configured"] is False and groq["connection"] is None
        assert groq["key_env"] == "GROQ_API_KEY" and groq["checkable"]
        local = next(p for p in body["providers"] if p["provider"] == "fastembed")
        assert local["key_configured"] is None and not local["checkable"]
        m = by_model(body, "groq", "openai/gpt-oss-120b")
        assert m["configured"] and not m["available"] and m["verified"] is None
        assert m["reason"]  # why it is unavailable (disabled in tests / no key)

        r = c.post("/api/providers/groq/check")
        assert r.json()["status"] == "not_configured" and not r.json()["ok"]
        assert c.get("/api/providers").json()["providers"][0]["connection"] is None
        assert c.post("/api/providers/fastembed/check").status_code == 404


def test_connection_check_reachable_lists_catalog_models(keyed):
    with client_for(keyed) as c:
        c.app.state.provider_listers = {"groq": lambda key, timeout: {"openai/gpt-oss-120b"}}
        r = c.post("/api/providers/groq/check").json()
        assert r["status"] == "reachable" and r["ok"] and r["latency_ms"] is not None
        assert r["models_listed"] == {
            "openai/gpt-oss-20b": False,  # configured, but not offered to this key
            "openai/gpt-oss-120b": True,
            "qwen/qwen3.8-27b": False,
        }
        body = c.get("/api/providers").json()
        groq = next(p for p in body["providers"] if p["provider"] == "groq")
        assert groq["key_configured"] and groq["connection"]["status"] == "reachable"
        # Reachable is not verified: no model completed a request.
        assert by_model(body, "groq", "openai/gpt-oss-120b")["verified"] is None


def test_connection_check_failure_is_classified_and_redacted(keyed):
    def reject(key, timeout):  # noqa: ANN001, ANN202
        raise groq_status(401)

    def leaky(key, timeout):  # noqa: ANN001, ANN202
        raise RuntimeError(f"bad key {key}")

    with client_for(keyed) as c:
        c.app.state.provider_listers = {"groq": reject}
        r = c.post("/api/providers/groq/check").json()
        assert r["status"] == "auth_error" and "API key" in r["message"]
        conn = c.get("/api/providers").json()["providers"][0]["connection"]
        assert conn["status"] == "auth_error" and conn["message"]

        c.app.state.provider_listers = {"groq": leaky}
        resp = c.post("/api/providers/groq/check")
        assert KEY not in resp.text
        assert KEY not in c.get("/api/providers").text


def test_classify_errors():
    import httpx

    assert classify(groq_status(403))[0] == "auth_error"
    assert classify(groq_status(429))[0] == "rate_limited"
    assert classify(httpx.ConnectTimeout("t"))[0] == "timeout"
    assert classify(httpx.ConnectError("c"))[0] == "unreachable"
    assert classify(groq_status(500))[0] == "error"


def test_real_calls_mark_models_verified_fakes_never_do(settings):
    with client_for(settings) as c:
        recorder = c.app.state.activity
        recorder._flush_interval = 0  # write every success in this test
        # A real provider implementation (with an injected client) instrumented like the
        # setup factories do it.
        llm = GroqLLM(
            "openai/gpt-oss-120b",
            api_key=None,
            client=FakeGroq(),
            retry=RetryPolicy(max_attempts=1),
        )
        instrument(
            llm,
            recorder,
            kind="llm",
            provider="groq",
            model="openai/gpt-oss-120b",
            methods=("generate",),
        )
        llm.generate([Message("user", "hi")])
        m = by_model(c.get("/api/providers").json(), "groq", "openai/gpt-oss-120b")
        assert m["verified"]["success_count"] == 1 and m["last_error"] is None

        failing = GroqLLM(
            "openai/gpt-oss-20b",
            api_key=None,
            client=FakeGroq(script=[groq_status(401)]),
            retry=RetryPolicy(max_attempts=1),
        )
        instrument(
            failing,
            recorder,
            kind="llm",
            provider="groq",
            model="openai/gpt-oss-20b",
            methods=("generate",),
        )
        with pytest.raises(Exception):  # noqa: B017 - the original error propagates
            failing.generate([Message("user", "hi")])
        m = by_model(c.get("/api/providers").json(), "groq", "openai/gpt-oss-20b")
        assert m["verified"] is None
        assert m["last_error"]["code"] == "provider_auth_error"
        assert m["last_error"]["after_last_success"] is True

        # A fake registered under a real provider name is used, but never recorded.
        c.app.state.llm_registry.register("groq", lambda e: EchoLLM(e.model))
        fake = c.app.state.llm_registry.get("groq", "openai/gpt-oss-120b")
        fake.generate([Message("user", "x")])
        m = by_model(c.get("/api/providers").json(), "groq", "openai/gpt-oss-120b")
        assert m["verified"]["success_count"] == 1  # unchanged


# ----------------------------------------------------------------------------- units


def make_recorder(tmp_path, interval=10.0):  # noqa: ANN001, ANN201
    from sqlalchemy import create_engine

    from app.db.base import Base

    engine = create_engine(f"sqlite:///{(tmp_path / 'a.db').as_posix()}")
    Base.metadata.create_all(engine)
    sf = sessionmaker(engine)
    return ActivityRecorder(lambda: sf, secrets=[KEY], flush_interval_s=interval), sf


def rows(sf):  # noqa: ANN001, ANN201
    with sf() as s:
        return {(r.kind, r.provider, r.model): r for r in s.query(ProviderActivity)}


class Thing:
    def work(self, items):  # noqa: ANN001, ANN201
        if items == ["boom"]:
            raise ValueError(f"failed with {KEY}")
        return len(items)


def test_recorder_aggregates_successes_and_writes_failures(tmp_path):
    rec, sf = make_recorder(tmp_path)
    t = instrument(Thing(), rec, kind="embedding", provider="p", model="m", methods=("work",))
    assert t.work([]) == 0  # empty batch: no provider work, not recorded
    assert rows(sf) == {}
    for _ in range(3):
        t.work(["a"])
    r = rows(sf)[("embedding", "p", "m")]
    assert r.success_count == 1  # first success written at once, the rest aggregated
    rec.flush()
    assert rows(sf)[("embedding", "p", "m")].success_count == 3
    with pytest.raises(ValueError):
        t.work(["boom"])
    r = rows(sf)[("embedding", "p", "m")]
    assert r.failure_count == 1 and r.last_error_code == "ValueError"
    assert KEY not in r.last_error_message and "***" in r.last_error_message


def test_recorder_failure_never_breaks_the_call(tmp_path):
    def broken():  # noqa: ANN202
        raise RuntimeError("database is gone")

    rec = ActivityRecorder(broken)
    t = instrument(Thing(), rec, kind="llm", provider="p", model="m", methods=("work",))
    assert t.work(["a"]) == 1
    with pytest.raises(ValueError):
        t.work(["boom"])


def test_sanitize():
    assert sanitize(f"x {KEY} y", [KEY]) == "x *** y"
    assert len(sanitize("a" * 1000, [])) <= 301
    assert sanitize("a\n  b", []) == "a b"


def test_provenance_classification():
    real = GroqLLM("m", api_key=None, client=FakeGroq())
    assert is_real_instance(real)
    assert not is_real_instance(JudgeLLM())
    assert not is_real_instance(CachedEmbeddingProvider(HashingEmbeddingProvider(), cache=None))

    cfg = {
        "index": {"embedding_provider": "fastembed", "embedding_model": "bge"},
        "retrieval": {"rerank": {"enabled": False}},
        "generation": {"provider": "inspect", "model": "echo-fake"},
        "judge": {"provider": "gemini", "model": "gemini-3.5-flash-lite"},
    }
    inferred = provenance_of({}, cfg)  # recorded before provenance tracking
    assert inferred["inferred"] and not inferred["real"]
    assert [c["real"] for c in inferred["components"]] == [True, False, True]
    recorded = {"provenance": {"real": True, "components": [], "inferred": False}}
    assert provenance_of(recorded, cfg)["real"] is True


def test_connection_rows_track_latest_outcome(tmp_path):
    rec, sf = make_recorder(tmp_path)
    rec.record_connection(
        "groq", ok=True, latency_ms=12.0, code=None, message=None, details={"models_listed": {}}
    )
    rec.record_connection(
        "groq", ok=False, latency_ms=None, code="timeout", message="slow", details={}
    )
    from app.api.routes.providers import _connection

    row = rows(sf)[("connection", "groq", "")]
    row.last_success_at = utcnow() - timedelta(minutes=1)
    assert _connection(row)["status"] == "timeout"


# ----------------------------------------------------------------------------- verify


def _register_real_groq(c, client):  # noqa: ANN001, ANN202
    """Register the real GroqLLM (injected client) instrumented like the setup factory."""

    def factory(e):  # noqa: ANN001, ANN202
        llm = GroqLLM(e.model, api_key=None, client=client, retry=RetryPolicy(max_attempts=1))
        return instrument(
            llm,
            c.app.state.activity,
            kind="llm",
            provider="groq",
            model=e.model,
            methods=("generate",),
        )

    c.app.state.llm_registry.register("groq", factory)


def test_verify_sends_one_minimal_request_and_marks_verified(settings):
    with client_for(settings) as c:
        fake_client = FakeGroq(content="OK")
        _register_real_groq(c, fake_client)
        r = c.post(
            "/api/providers/groq/verify", json={"kind": "llm", "model": "openai/gpt-oss-20b"}
        )
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] and body["verified"] and body["real_provider"]
        assert body["details"]["reply"] == "OK" and body["max_tokens"] == 256
        assert len(fake_client.requests) == 1
        req = fake_client.requests[0]
        assert req["model"] == "openai/gpt-oss-20b" and req["max_tokens"] == 256
        # Visible immediately (flushed), as verified - not merely reachable.
        m = by_model(c.get("/api/providers").json(), "groq", "openai/gpt-oss-20b")
        assert m["verified"]["success_count"] == 1


def test_verify_failure_is_returned_and_recorded_never_substituted(settings):
    with client_for(settings) as c:
        fake_client = FakeGroq(script=[groq_status(404)])
        _register_real_groq(c, fake_client)
        body = c.post(
            "/api/providers/groq/verify", json={"kind": "llm", "model": "openai/gpt-oss-20b"}
        ).json()
        assert body["ok"] is False and body["verified"] is False
        assert body["code"] == "model_not_found"
        assert [q["model"] for q in fake_client.requests] == ["openai/gpt-oss-20b"]
        m = by_model(c.get("/api/providers").json(), "groq", "openai/gpt-oss-20b")
        assert m["verified"] is None and m["last_error"]["code"] == "model_not_found"


def test_verify_with_a_fake_provider_is_never_verified(settings):
    with client_for(settings) as c:
        c.app.state.llm_registry.register("groq", lambda e: EchoLLM(e.model))
        body = c.post(
            "/api/providers/groq/verify", json={"kind": "llm", "model": "openai/gpt-oss-20b"}
        ).json()
        assert body["ok"] is True and body["verified"] is False
        assert body["real_provider"] is False and "not a live verification" in body["message"]
        m = by_model(c.get("/api/providers").json(), "groq", "openai/gpt-oss-20b")
        assert m["verified"] is None


def test_verify_rejects_unknown_models_and_local_providers(settings):
    with client_for(settings) as c:
        r = c.post("/api/providers/groq/verify", json={"kind": "llm", "model": "gpt-x"})
        assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_in_catalog"
        r = c.post(
            "/api/providers/groq/verify",
            json={"kind": "embedding", "model": "openai/gpt-oss-20b"},
        )
        assert r.json()["error"]["code"] == "model_not_in_catalog"
        r = c.post(
            "/api/providers/fastembed/verify",
            json={"kind": "embedding", "model": "BAAI/bge-small-en-v1.5"},
        )
        assert r.status_code == 404 and r.json()["error"]["code"] == "provider_not_verifiable"
        r = c.post("/api/providers/groq/verify", json={"kind": "reranker", "model": "x"})
        assert r.status_code == 422
        # No key / provider not enabled: reported, nothing is called or recorded.
        body = c.post(
            "/api/providers/gemini/verify", json={"kind": "llm", "model": "gemini-3.5-flash-lite"}
        ).json()
        assert body["ok"] is False and body["code"]
        gemini = by_model(c.get("/api/providers").json(), "gemini", "gemini-3.5-flash-lite")
        assert gemini["last_error"] is None


def test_verify_embedding_bypasses_the_cache(settings):
    from types import SimpleNamespace

    from app.services.embeddings.gemini import GeminiEmbeddingProvider

    calls = []

    def embed_content(*, model, contents, config):  # noqa: ANN001, ANN202
        calls.append((model, list(contents)))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 768) for _ in contents])

    client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    with client_for(settings) as c:

        def factory(e):  # noqa: ANN001, ANN202
            p = GeminiEmbeddingProvider(e.model, e.dimension, api_key=None, client=client)
            return instrument(
                p,
                c.app.state.activity,
                kind="embedding",
                provider="gemini",
                model=e.model,
                methods=("embed_documents", "embed_query"),
            )

        reg = c.app.state.embedding_registry
        reg.register("gemini", factory)
        assert isinstance(reg.get("gemini", "gemini-embedding-001"), CachedEmbeddingProvider)
        for _ in range(2):  # a cache hit would prove nothing: both calls reach the provider
            body = c.post(
                "/api/providers/gemini/verify",
                json={"kind": "embedding", "model": "gemini-embedding-001"},
            ).json()
            assert body["verified"] and body["details"]["dimension"] == 768
        assert len(calls) == 2
