"""Groq / Gemini LLM providers with injected fake clients raising the real SDK errors."""

from __future__ import annotations

from types import SimpleNamespace

import groq
import httpx
import pytest
from google.genai import errors as genai_errors

from app.core.config import ModelEntry
from app.core.errors import ProviderError, ProviderNotConfiguredError, RateLimitedError
from app.core.model_registry import ModelRegistry
from app.core.rate_limit import RateLimiter
from app.core.retry import RetryPolicy
from app.services.generation.base import Message
from app.services.generation.providers import EmptyCompletionError, GeminiLLM, GroqLLM

MSGS = [
    Message("system", "sys rules"),
    Message("user", "hello"),
    Message("assistant", "hi"),
    Message("user", "question"),
]
POLICY = RetryPolicy(max_attempts=3, base_delay_s=0.01, max_delay_s=5)


def _resp(code: int, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(
        code, headers=headers or {}, request=httpx.Request("POST", "https://example.invalid")
    )


def groq_status(code: int, headers: dict | None = None) -> groq.APIStatusError:
    cls = {
        401: groq.AuthenticationError,
        403: groq.PermissionDeniedError,
        404: groq.NotFoundError,
        429: groq.RateLimitError,
        400: groq.BadRequestError,
    }.get(code, groq.InternalServerError)
    return cls(
        f"HTTP {code}", response=_resp(code, headers), body={"error": {"message": f"fake {code}"}}
    )


USAGE = SimpleNamespace(prompt_tokens=50, completion_tokens=7)


class FakeGroq:
    def __init__(
        self,
        script: list | None = None,
        content: str = "the answer [1]",
        usage: object = USAGE,
    ) -> None:
        self.script, self.content, self.usage = list(script or []), content, usage
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):  # noqa: ANN003, ANN202
        self.requests.append(kw)
        step = self.script.pop(0) if self.script else None
        if isinstance(step, BaseException):
            raise step
        msg = SimpleNamespace(content=self.content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=self.usage
        )


def _groq(client, sleeps=None, limiter=None) -> GroqLLM:  # noqa: ANN001
    return GroqLLM(
        "llama-x",
        api_key=None,
        client=client,
        retry=POLICY,
        rate_limiter=limiter,
        sleep=(sleeps.append if sleeps is not None else lambda _s: None),
    )


def test_groq_success_maps_messages_usage_latency_and_options():
    c = FakeGroq()
    r = _groq(c).generate(MSGS, temperature=0.3, max_tokens=256, json_mode=True)
    assert r.text == "the answer [1]" and r.provider == "groq" and r.model == "llama-x"
    assert (r.usage.input_tokens, r.usage.output_tokens) == (50, 7)
    assert r.latency_ms >= 0 and r.finish_reason == "stop"
    req = c.requests[0]
    assert req["model"] == "llama-x" and req["temperature"] == 0.3 and req["max_tokens"] == 256
    assert req["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in req["messages"]] == ["system", "user", "assistant", "user"]


def test_groq_missing_usage_is_none_not_estimated():
    r = _groq(FakeGroq(usage=None)).generate(MSGS)
    assert r.usage.input_tokens is None and r.usage.output_tokens is None


def test_groq_rate_limit_retries_with_retry_after_then_succeeds():
    sleeps: list[float] = []
    c = FakeGroq([groq_status(429, {"retry-after": "3"}), None])
    assert _groq(c, sleeps).generate(MSGS).text
    assert sleeps == [3.0] and len(c.requests) == 2


def test_groq_rate_limit_exhausted_raises_rate_limited():
    c = FakeGroq([groq_status(429)] * 3)
    with pytest.raises(RateLimitedError):
        _groq(c).generate(MSGS)
    assert len(c.requests) == 3


@pytest.mark.parametrize(
    "exc",
    [
        groq_status(500),
        groq_status(503),
        groq.APITimeoutError(request=httpx.Request("POST", "https://x")),
        groq.APIConnectionError(request=httpx.Request("POST", "https://x")),
    ],
)
def test_groq_transient_errors_retry(exc):
    c = FakeGroq([exc, None])
    assert _groq(c).generate(MSGS).text and len(c.requests) == 2


@pytest.mark.parametrize(
    ("code", "err"),
    [
        (401, "provider_auth_error"),
        (403, "provider_auth_error"),
        (404, "model_not_found"),
        (400, "provider_bad_request"),
    ],
)
def test_groq_auth_and_client_errors_fail_fast(code, err):
    c = FakeGroq([groq_status(code), None])
    with pytest.raises(ProviderError) as e:
        _groq(c).generate(MSGS)
    assert e.value.code == err and len(c.requests) == 1
    if code == 401:
        assert "API key" in e.value.message


def test_groq_empty_completion_is_an_error():
    with pytest.raises(EmptyCompletionError):
        _groq(FakeGroq(content="  ")).generate(MSGS)


def test_groq_uses_rate_limiter_and_requires_key():
    now, waits = [0.0], []
    limiter = RateLimiter(
        1,
        60,
        clock=lambda: now[0],
        sleep=lambda s: (waits.append(s), now.__setitem__(0, now[0] + s)),
    )
    llm = _groq(FakeGroq(), limiter=limiter)
    llm.generate(MSGS)
    llm.generate(MSGS)
    assert waits == [60]
    with pytest.raises(ProviderNotConfiguredError, match="GROQ_API_KEY"):
        GroqLLM("m", api_key=None)


# ------------------------------------------------------------------ Gemini


class FakeGemini:
    def __init__(
        self, script: list | None = None, text: str = "gem answer [1]", usage: bool = True
    ) -> None:
        self.script, self.text, self.usage = list(script or []), text, usage
        self.requests: list[dict] = []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, *, model, contents, config):  # noqa: ANN001, ANN202
        self.requests.append({"model": model, "contents": contents, "config": config})
        step = self.script.pop(0) if self.script else None
        if isinstance(step, BaseException):
            raise step
        meta = (
            SimpleNamespace(prompt_token_count=40, candidates_token_count=9) if self.usage else None
        )
        cand = SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))
        return SimpleNamespace(
            text=self.text, candidates=[cand], usage_metadata=meta, prompt_feedback=None
        )


def gemini_error(code: int) -> genai_errors.APIError:
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(
        code, {"error": {"code": code, "message": f"fake {code}", "status": "X"}}, _resp(code)
    )


def _gem(client, **kw) -> GeminiLLM:  # noqa: ANN001
    return GeminiLLM(
        "gemini-x", api_key=None, client=client, retry=POLICY, sleep=lambda _s: None, **kw
    )


def test_gemini_maps_system_instruction_roles_usage_and_thinking():
    c = FakeGemini()
    r = _gem(c, params={"thinking_budget": 0}).generate(
        MSGS, temperature=0.1, max_tokens=99, json_mode=True
    )
    assert r.text == "gem answer [1]" and r.provider == "gemini" and r.finish_reason == "STOP"
    assert (r.usage.input_tokens, r.usage.output_tokens) == (40, 9)
    cfg = c.requests[0]["config"]
    assert cfg.system_instruction == "sys rules" and cfg.max_output_tokens == 99
    assert cfg.response_mime_type == "application/json" and cfg.thinking_config.thinking_budget == 0
    assert [x.role for x in c.requests[0]["contents"]] == ["user", "model", "user"]


def test_gemini_errors():
    c = FakeGemini([gemini_error(429), gemini_error(503), None])
    assert _gem(c).generate(MSGS).text and len(c.requests) == 3
    with pytest.raises(ProviderError) as e:
        _gem(FakeGemini([gemini_error(403)])).generate(MSGS)
    assert e.value.code == "provider_auth_error"
    with pytest.raises(EmptyCompletionError):
        _gem(FakeGemini(text="")).generate(MSGS)
    r = _gem(FakeGemini(usage=False)).generate(MSGS)
    assert r.usage.input_tokens is None


# ------------------------------------------------------------------ registry


def test_llm_registry_never_substitutes():
    reg: ModelRegistry = ModelRegistry("llm", [ModelEntry(provider="groq", model="a")])
    reg.register_unavailable("gemini", "GEMINI_API_KEY is not set")
    reg.register("groq", lambda e: _groq(FakeGroq()))  # returns model "llama-x" != "a"
    with pytest.raises(RuntimeError, match="different model"):
        reg.get("groq", "a")
    with pytest.raises(ProviderNotConfiguredError) as e:
        reg.get("groq", "b")
    assert e.value.code == "llm_model_unknown"
    with pytest.raises(ProviderNotConfiguredError, match="GEMINI_API_KEY") as e:
        reg.get("gemini", "x")
    assert e.value.code == "llm_provider_unavailable"
    status = {s["provider"]: s for s in reg.status()}
    assert status["gemini"]["available"] is False and status["groq"]["available"] is True


def test_groq_passes_reasoning_params_from_the_catalog_only():
    c = FakeGroq()
    params = {"reasoning_effort": "low", "reasoning_format": "hidden", "other": 1}
    GroqLLM("m", api_key=None, client=c, params=params).generate(MSGS)
    req = c.requests[0]
    assert req["reasoning_effort"] == "low" and req["reasoning_format"] == "hidden"
    assert "other" not in req
    c2 = FakeGroq()
    GroqLLM("m", api_key=None, client=c2).generate(MSGS)
    assert "reasoning_effort" not in c2.requests[0]
