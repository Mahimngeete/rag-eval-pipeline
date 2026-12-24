"""Hardening: secret redaction, blank keys, rate-limit handling, request ids, headers."""

from __future__ import annotations

import csv
import io
import json
import logging
from types import SimpleNamespace

import groq
import httpx
import pytest
import structlog
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from pydantic import ValidationError

from app.core import secrets
from app.core.config import Settings
from app.core.errors import ProviderError, RateLimitedError
from app.core.retry import RetryPolicy, TransientProviderError, call_with_retry, rate_limit_hints
from app.services.experiments.reports import results_csv
from app.services.generation.base import Message
from app.services.generation.providers import GeminiLLM, GroqLLM
from app.services.jobs.runner import JobRunner

FAKE_GROQ_KEY = "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"  # pattern-shaped, not a real key
FAKE_SECRET = "registered-secret-value-123"
MSGS = [Message("user", "hi")]


@pytest.fixture(autouse=True)
def _registered_secret():
    secrets.register(FAKE_SECRET)
    yield


# ------------------------------------------------------------------ redaction


def test_redact_replaces_registered_values_and_key_patterns():
    text = f"key={FAKE_SECRET} other={FAKE_GROQ_KEY} google=AIza{'x' * 35} ok"
    out = secrets.redact(text)
    assert FAKE_SECRET not in out and FAKE_GROQ_KEY not in out and "AIza" not in out
    assert out.endswith(" ok") and out.count(secrets.REDACTED) == 3
    nested = secrets.redact_obj({"a": [f"x {FAKE_SECRET}", 3], "b": {"c": FAKE_GROQ_KEY}})
    assert nested == {"a": ["x ***", 3], "b": {"c": "***"}}
    assert secrets.redact(None) is None and secrets.redact("") == ""


def test_short_values_are_not_registered():
    secrets.register("abc", "   ", None)
    assert secrets.redact("abc stays") == "abc stays"


def test_logs_never_contain_secret_values(capsys):
    from app.core.logging import configure_logging

    configure_logging("INFO", json=True)
    log = structlog.get_logger("t")
    try:
        raise RuntimeError(f"SDK said: bad key {FAKE_SECRET}")
    except RuntimeError:
        log.exception("boom", detail=f"value {FAKE_GROQ_KEY}", nested={"k": FAKE_SECRET})
    out = capsys.readouterr().out
    assert out and FAKE_SECRET not in out and FAKE_GROQ_KEY not in out
    assert "SDK said: bad key ***" in out
    logging.getLogger().handlers.clear()


def test_job_errors_are_redacted(settings):
    from app.db.migrate import upgrade_to_head
    from app.db.models import Job
    from app.db.session import get_sessionmaker, init_engine

    settings.ensure_dirs()
    upgrade_to_head(settings.resolved_database_url)
    init_engine(settings.resolved_database_url)
    sf = get_sessionmaker()

    def fail(_ctx):  # noqa: ANN001, ANN202
        raise RuntimeError(f"provider echoed {FAKE_GROQ_KEY}")

    job_id = JobRunner(sf, inline=True).submit("t", {}, fail)
    with sf() as s:
        err = s.get(Job, job_id).error
    assert FAKE_GROQ_KEY not in err and "***" in err


# ------------------------------------------------------------------ settings


@pytest.mark.parametrize("raw", ["", "   ", '""', "''"])
def test_blank_keys_are_unset(raw):
    s = Settings(_env_file=None, groq_api_key=raw, gemini_api_key=raw)
    assert s.groq_api_key is None and s.gemini_api_key is None


def test_keys_are_stripped_of_whitespace_and_quotes():
    s = Settings(_env_file=None, groq_api_key='  "abc123secret"  ')
    assert s.groq_api_key.get_secret_value() == "abc123secret"


def test_blank_key_in_env_file_shows_as_not_configured(tmp_path, settings):
    """Regression: GROQ_API_KEY= (blank, e.g. during rotation) was reported as configured."""
    from app.main import create_app

    env = tmp_path / "blank.env"
    env.write_text("GROQ_API_KEY=\nGEMINI_API_KEY=   \n", encoding="utf-8")
    s = Settings(
        _env_file=str(env),
        env="test",
        data_dir=settings.data_dir,
        config_dir=settings.config_dir,
        allowed_hosts=settings.allowed_hosts,
        jobs_inline=True,
        enabled_embedding_providers=[],
        enabled_llm_providers=["groq", "gemini"],
        enabled_rerankers=[],
    )
    assert s.groq_api_key is None and s.gemini_api_key is None
    with TestClient(create_app(s)) as c:
        provs = {p["provider"]: p for p in c.get("/api/providers").json()["providers"]}
        assert provs["groq"]["key_configured"] is False
        assert provs["gemini"]["key_configured"] is False
        sec = {x["env"]: x for x in c.get("/api/settings").json()["secrets"]}
        assert sec["GROQ_API_KEY"]["configured"] is False


# ------------------------------------------------------------------ rate limits


@pytest.mark.parametrize(
    ("message", "wait", "daily"),
    [
        (
            "Rate limit on tokens per day (TPD): Limit 100000. Please try again in 1h2m3.5s.",
            3723.5,
            True,
        ),
        ("Rate limit on requests per minute (RPM). Please try again in 7.66s.", 7.66, False),
        ("Please try again in 2m59.56s", 179.56, False),
        (
            "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier. Please retry in 41.2s.",
            41.2,
            True,
        ),
        ("Please try again in 500ms", None, False),
        ("", None, False),
    ],
)
def test_rate_limit_hints(message, wait, daily):
    assert rate_limit_hints(message) == (wait, daily)


def _raise_once(exc):  # noqa: ANN001, ANN202
    calls = {"n": 0}

    def fn():  # noqa: ANN202
        calls["n"] += 1
        if calls["n"] == 1:
            raise exc
        return "ok"

    return fn, calls


def test_provider_requested_wait_is_honoured_beyond_backoff_cap():
    sleeps: list[float] = []
    fn, _ = _raise_once(TransientProviderError("429", rate_limited=True, retry_after=41.0))
    policy = RetryPolicy(max_attempts=3, max_delay_s=30)
    assert call_with_retry(fn, policy=policy, operation="t", sleep=sleeps.append) == "ok"
    assert sleeps == [41.0]


def test_wait_longer_than_limit_fails_fast():
    sleeps: list[float] = []
    fn, calls = _raise_once(TransientProviderError("429", rate_limited=True, retry_after=600.0))
    with pytest.raises(RateLimitedError) as e:
        call_with_retry(fn, policy=RetryPolicy(), operation="t", sleep=sleeps.append)
    assert e.value.code == "rate_limited" and e.value.details["retry_after_s"] == 600.0
    assert sleeps == [] and calls["n"] == 1


def test_daily_quota_fails_fast_without_retrying():
    fn, calls = _raise_once(
        TransientProviderError("429", rate_limited=True, retry_after=5.0, quota_exhausted=True)
    )
    with pytest.raises(RateLimitedError) as e:
        call_with_retry(fn, policy=RetryPolicy(), operation="t", sleep=lambda _s: None)
    assert e.value.code == "provider_quota_exhausted" and e.value.status_code == 429
    assert calls["n"] == 1


def _groq_429(message: str) -> groq.RateLimitError:
    resp = httpx.Response(429, request=httpx.Request("POST", "https://example.invalid"))
    return groq.RateLimitError("429", response=resp, body={"error": {"message": message}})


class _Groq:
    def __init__(self, script):  # noqa: ANN001
        self.script, self.n = list(script), 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_kw):  # noqa: ANN003, ANN202
        self.n += 1
        step = self.script.pop(0) if self.script else None
        if isinstance(step, BaseException):
            raise step
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")])


def test_groq_daily_token_quota_is_reported_not_retried():
    client = _Groq(
        [_groq_429("Rate limit reached on tokens per day (TPD). Please try again in 1h2m.")]
    )
    llm = GroqLLM("m", api_key=None, client=client, sleep=lambda _s: None)
    with pytest.raises(RateLimitedError) as e:
        llm.generate(MSGS)
    assert e.value.code == "provider_quota_exhausted" and client.n == 1
    assert e.value.details["retry_after_s"] == 3720


def test_groq_per_minute_limit_waits_as_asked_then_succeeds():
    sleeps: list[float] = []
    client = _Groq(
        [_groq_429("Rate limit on requests per minute (RPM). Please try again in 7.66s.")]
    )
    llm = GroqLLM("m", api_key=None, client=client, sleep=sleeps.append)
    assert llm.generate(MSGS).text == "ok" and sleeps == [7.66]


def test_provider_error_messages_are_redacted_at_the_boundary():
    resp = httpx.Response(401, request=httpx.Request("POST", "https://example.invalid"))
    exc = groq.AuthenticationError(
        "401", response=resp, body={"error": {"message": f"Invalid API Key {FAKE_GROQ_KEY}"}}
    )
    llm = GroqLLM("m", api_key=None, client=_Groq([exc]), sleep=lambda _s: None)
    with pytest.raises(ProviderError) as e:
        llm.generate(MSGS)
    assert FAKE_GROQ_KEY not in e.value.message and e.value.code == "provider_auth_error"


class _Gemini:
    def __init__(self, script=None, meta=None):  # noqa: ANN001
        self.script, self.meta, self.n = list(script or []), meta, 0
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, **_kw):  # noqa: ANN003, ANN202
        self.n += 1
        step = self.script.pop(0) if self.script else None
        if isinstance(step, BaseException):
            raise step
        cand = SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))
        return SimpleNamespace(text="ok", candidates=[cand], usage_metadata=self.meta)


def _gemini_error(code: int, message: str) -> genai_errors.APIError:
    resp = httpx.Response(code, request=httpx.Request("POST", "https://example.invalid"))
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": "X"}}, resp)


def test_gemini_thinking_tokens_count_as_output():
    meta = SimpleNamespace(prompt_token_count=10, candidates_token_count=4, thoughts_token_count=6)
    r = GeminiLLM("g", api_key=None, client=_Gemini(meta=meta)).generate(MSGS)
    assert (r.usage.input_tokens, r.usage.output_tokens) == (10, 10)
    meta = SimpleNamespace(
        prompt_token_count=10, candidates_token_count=4, thoughts_token_count=None
    )
    r = GeminiLLM("g", api_key=None, client=_Gemini(meta=meta)).generate(MSGS)
    assert r.usage.output_tokens == 4


def test_gemini_per_minute_quota_waits_retry_delay_from_message():
    sleeps: list[float] = []
    err = _gemini_error(429, "Quota exceeded for metric PerMinute. Please retry in 41.2s.")
    client = _Gemini([err])
    llm = GeminiLLM("g", api_key=None, client=client, sleep=sleeps.append)
    assert llm.generate(MSGS).text == "ok" and sleeps == [41.2] and client.n == 2


def test_gemini_unknown_model_fails_fast_with_model_not_found():
    client = _Gemini([_gemini_error(404, "models/g is not found for API version v1beta")])
    with pytest.raises(ProviderError) as e:
        GeminiLLM("g", api_key=None, client=client, sleep=lambda _s: None).generate(MSGS)
    assert e.value.code == "model_not_found" and client.n == 1


# ------------------------------------------------------------------ HTTP layer


def test_request_id_is_validated_and_security_headers_are_set(client):
    ok = client.get("/api/health", headers={"x-request-id": "abc-123_x.y"})
    assert ok.headers["x-request-id"] == "abc-123_x.y"
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["x-frame-options"] == "DENY"
    assert ok.headers["referrer-policy"] == "no-referrer"
    for bad in ["a" * 65, "abc def", "x\ry", "<script>"]:
        r = client.get("/api/health", headers={"x-request-id": bad})
        rid = r.headers["x-request-id"]
        assert rid != bad and len(rid) == 12


def test_error_envelope_redacts_secrets(settings):
    from app.main import create_app

    app = create_app(settings)

    @app.get("/api/_boom")
    def _boom():  # noqa: ANN202
        raise ProviderError(f"upstream said {FAKE_SECRET}", details={"raw": FAKE_GROQ_KEY})

    with TestClient(app) as c:
        body = c.get("/api/_boom").json()
    text = json.dumps(body)
    assert FAKE_SECRET not in text and FAKE_GROQ_KEY not in text
    assert body["error"]["message"] == "upstream said ***"


@pytest.mark.parametrize(
    "bad",
    [
        {"max_retries": 0},
        {"index_batch_size": 0},
        {"local_embedding_batch_size": 0},
        {"job_workers": 0},
        {"max_upload_mb": 0},
        {"request_timeout_s": 0},
    ],
)
def test_settings_that_cannot_work_are_rejected_at_startup(bad):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)


def test_unknown_host_header_is_rejected(client):
    """DNS rebinding: a foreign domain that resolves to this computer must not reach the API."""
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400


def test_default_hosts_are_local_only():
    assert Settings(_env_file=None).allowed_hosts == ["localhost", "127.0.0.1"]


def test_csv_text_cells_cannot_become_spreadsheet_formulas():
    row = {
        "question_id": "1",
        "question": {"question": "=HYPERLINK(1)", "external_id": "q-1"},
        "retrieval_metrics": {"values": {"hit@1": 1.0}},
        "answer_metrics": {},
        "execution_status": "ok",
        "error": None,
        "answer_status": "grounded",
        "refusal": None,
        "generated_answer": "@SUM(1)",
        "reference_answer": "5 days",
        "latency": {},
        "token_usage": {},
        "failure_tags": [],
    }
    (out,) = csv.DictReader(io.StringIO(results_csv([row], [1])))
    assert out["question"] == "'=HYPERLINK(1)" and out["generated_answer"] == "'@SUM(1)"
    assert out["external_id"] == "q-1" and out["reference_answer"] == "5 days"
    assert out["hit@1"] == "1.0"
