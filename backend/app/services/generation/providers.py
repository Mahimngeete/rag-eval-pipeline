"""Groq and Gemini chat providers behind :class:`LLMProvider`.

Shared behaviour:
* model names come from ``configs/models.yaml`` only;
* SDK-level retries are disabled - ``call_with_retry`` retries transient failures
  (429 / 408 / 5xx / timeouts / connection errors) with backoff, honouring Retry-After;
* authentication (401/403), bad requests (400/422) and unknown models (404) fail at once
  with specific error codes;
* a client-side RPM limiter runs before every request;
* an empty completion is an error, never an empty answer;
* latency is measured around the successful request; token usage is copied from the
  response when the provider reports it (``None`` otherwise - never estimated).
"""

from __future__ import annotations

import time
from typing import Any

import httpx
import structlog

from app.core.errors import ProviderError, ProviderNotConfiguredError
from app.core.rate_limit import RateLimiter
from app.core.retry import (
    RetryPolicy,
    TransientProviderError,
    call_with_retry,
    rate_limit_hints,
)
from app.core.secrets import redact
from app.services.generation.base import LLMProvider, LLMResponse, Message, TokenUsage

log = structlog.get_logger(__name__)

TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
PERMANENT_CODES = {
    400: "provider_bad_request",
    401: "provider_auth_error",
    403: "provider_auth_error",
    404: "model_not_found",
    413: "provider_request_too_large",
    422: "provider_bad_request",
}


class EmptyCompletionError(ProviderError):
    code = "empty_completion"


def retry_after_from(response: Any) -> float | None:
    headers = getattr(response, "headers", None) or {}
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def status_error(provider: str, status: int, message: str, retry_after: float | None) -> Exception:
    message = redact(message)
    if status in TRANSIENT_STATUS:
        hinted, daily = rate_limit_hints(message) if status == 429 else (None, False)
        return TransientProviderError(
            f"{provider} HTTP {status}: {message}",
            rate_limited=status == 429,
            retry_after=retry_after if retry_after is not None else hinted,
            quota_exhausted=daily,
        )
    code = PERMANENT_CODES.get(status, "provider_error")
    hint = " - check the API key" if code == "provider_auth_error" else ""
    return ProviderError(
        f"{provider} rejected the request (HTTP {status}){hint}: {message}",
        code=code,
        details={"provider": provider, "status": status},
    )


class _BaseLLM(LLMProvider):
    provider_name = ""

    def __init__(
        self,
        model: str,
        *,
        params: dict[str, Any] | None = None,
        retry: RetryPolicy | None = None,
        rate_limiter: RateLimiter | None = None,
        sleep: Any = None,
    ) -> None:
        self.provider = self.provider_name
        self.model = model
        self.params = dict(params or {})
        self.retry = retry or RetryPolicy()
        self.rate_limiter = rate_limiter
        self._sleep = sleep

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:  # noqa: ANN001
        raise NotImplementedError

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        def attempt() -> LLMResponse:
            if self.rate_limiter is not None:
                self.rate_limiter.acquire()
            return self._call(messages, temperature, max_tokens, json_mode)

        kwargs = {"sleep": self._sleep} if self._sleep else {}
        return call_with_retry(
            attempt,
            policy=self.retry,
            operation=f"{self.provider}.generate[{self.model}]",
            **kwargs,
        )


GROQ_PARAMS = ("reasoning_effort", "reasoning_format")


class GroqLLM(_BaseLLM):
    provider_name = "groq"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None,
        timeout_s: float = 60.0,
        client: Any = None,
        **kw: Any,
    ) -> None:
        super().__init__(model, **kw)
        if client is None:
            if not api_key:
                raise ProviderNotConfiguredError(
                    "GROQ_API_KEY is not set", code="provider_not_configured"
                )
            import groq

            client = groq.Groq(api_key=api_key, timeout=timeout_s, max_retries=0)
        self._client = client

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:  # noqa: ANN001
        import groq

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for name in GROQ_PARAMS:  # reasoning controls for reasoning models (models.yaml)
            if name in self.params:
                kwargs[name] = self.params[name]
        t0 = time.perf_counter()
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except groq.APIStatusError as exc:
            raise status_error(
                "Groq", exc.status_code, _message(exc), retry_after_from(exc.response)
            ) from exc
        except groq.APITimeoutError as exc:
            raise TransientProviderError(redact(f"Groq request timed out: {exc}")) from exc
        except groq.APIConnectionError as exc:
            raise TransientProviderError(redact(f"Groq connection error: {exc}")) from exc
        latency = (time.perf_counter() - t0) * 1000
        choices = getattr(resp, "choices", None) or []
        text = (choices[0].message.content or "") if choices else ""
        if not text.strip():
            raise EmptyCompletionError("Groq returned an empty completion")
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency, 1),
            usage=TokenUsage(
                input_tokens=getattr(usage, "prompt_tokens", None),
                output_tokens=getattr(usage, "completion_tokens", None),
            ),
            finish_reason=getattr(choices[0], "finish_reason", None),
        )


class GeminiLLM(_BaseLLM):
    provider_name = "gemini"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None,
        timeout_s: float = 60.0,
        client: Any = None,
        **kw: Any,
    ) -> None:
        super().__init__(model, **kw)
        if client is None:
            if not api_key:
                raise ProviderNotConfiguredError(
                    "GEMINI_API_KEY is not set", code="provider_not_configured"
                )
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
            )
        self._client = client

    def _call(self, messages, temperature, max_tokens, json_mode) -> LLMResponse:  # noqa: ANN001
        from google.genai import errors as genai_errors
        from google.genai import types

        system = "\n\n".join(m.content for m in messages if m.role == "system") or None
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
            if m.role != "system"
        ]
        cfg: dict[str, Any] = {"system_instruction": system, "temperature": temperature}
        if max_tokens:
            cfg["max_output_tokens"] = max_tokens
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        if "thinking_budget" in self.params:
            cfg["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.params["thinking_budget"]
            )
        t0 = time.perf_counter()
        try:
            resp = self._client.models.generate_content(
                model=self.model, contents=contents, config=types.GenerateContentConfig(**cfg)
            )
        except genai_errors.APIError as exc:
            status = int(getattr(exc, "code", 0) or 0)
            message = getattr(exc, "message", None) or str(exc)
            raise status_error("Gemini", status, message, retry_after_from(exc.response)) from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise TransientProviderError(redact(f"Gemini request timed out: {exc}")) from exc
        except (httpx.TransportError, ConnectionError) as exc:
            raise TransientProviderError(redact(f"Gemini connection error: {exc}")) from exc
        latency = (time.perf_counter() - t0) * 1000
        text = _gemini_text(resp)
        candidates = getattr(resp, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        finish = getattr(finish, "name", finish)
        if not text.strip():
            feedback = getattr(resp, "prompt_feedback", None)
            raise EmptyCompletionError(
                "Gemini returned an empty completion",
                details={"finish_reason": str(finish), "prompt_feedback": str(feedback)},
            )
        meta = getattr(resp, "usage_metadata", None)
        output = getattr(meta, "candidates_token_count", None)
        thoughts = getattr(meta, "thoughts_token_count", None)
        if isinstance(output, int) and isinstance(thoughts, int):
            output += thoughts  # thinking tokens are billed as output tokens
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            latency_ms=round(latency, 1),
            usage=TokenUsage(
                input_tokens=getattr(meta, "prompt_token_count", None),
                output_tokens=output,
            ),
            finish_reason=str(finish) if finish is not None else None,
        )


def _gemini_text(resp: Any) -> str:
    try:
        return resp.text or ""
    except (ValueError, AttributeError):  # no text parts (blocked / empty candidate)
        return ""


def _message(exc: Any) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return getattr(exc, "message", None) or str(exc)
