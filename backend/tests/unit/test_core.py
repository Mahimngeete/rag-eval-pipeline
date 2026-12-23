from __future__ import annotations

import pytest

from app.core.config import REPO_ROOT, Settings, load_app_config
from app.core.errors import ProviderError, RateLimitedError
from app.core.hashing import config_hash
from app.core.rate_limit import RateLimiter
from app.core.retry import RetryPolicy, TransientProviderError, call_with_retry


# --- hashing ---------------------------------------------------------------
def test_config_hash_is_order_independent():
    a = {"strategy": "fixed", "params": {"chunk_size": 800, "chunk_overlap": 120}}
    b = {"params": {"chunk_overlap": 120, "chunk_size": 800}, "strategy": "fixed"}
    assert config_hash(a) == config_hash(b)


def test_config_hash_changes_with_values():
    assert config_hash({"chunk_size": 800}) != config_hash({"chunk_size": 801})


# --- config ----------------------------------------------------------------
def test_yaml_catalog_loads_and_has_no_empty_sections():
    cfg = load_app_config(REPO_ROOT / "configs")
    assert cfg.models.llm and cfg.models.embedding and cfg.models.reranker
    assert all(e.dimension for e in cfg.models.embedding), "embedding entries need a dimension"
    assert cfg.presets["retrieval"]["top_k"] > 0


def test_missing_price_returns_none_not_a_guess():
    cfg = load_app_config(REPO_ROOT / "configs")
    assert cfg.price_for("groq", "definitely-not-a-model") is None


def test_settings_csv_env_parsing(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CORS_ORIGINS", "http://a.test, http://b.test")
    s = Settings(data_dir=tmp_path, _env_file=None)
    assert s.cors_origins == ["http://a.test", "http://b.test"]


def test_secrets_are_not_revealed_in_repr(tmp_path):
    s = Settings(data_dir=tmp_path, gemini_api_key="super-secret-value", _env_file=None)
    assert "super-secret-value" not in repr(s)
    assert s.gemini_api_key.get_secret_value() == "super-secret-value"


# --- retry -----------------------------------------------------------------
def _flaky(failures: int, *, rate_limited: bool = False, retry_after: float | None = None):
    state = {"n": 0}

    def fn():
        state["n"] += 1
        if state["n"] <= failures:
            raise TransientProviderError("boom", rate_limited=rate_limited, retry_after=retry_after)
        return "ok"

    return fn, state


def test_retry_succeeds_after_transient_failures():
    sleeps: list[float] = []
    fn, state = _flaky(2)
    out = call_with_retry(
        fn, policy=RetryPolicy(max_attempts=5), operation="t", sleep=sleeps.append
    )
    assert out == "ok" and state["n"] == 3 and len(sleeps) == 2


def test_retry_exhaustion_raises_provider_error():
    fn, _ = _flaky(10)
    with pytest.raises(ProviderError) as ei:
        call_with_retry(fn, policy=RetryPolicy(max_attempts=3), operation="t", sleep=lambda _: None)
    assert ei.value.details["attempts"] == 3
    assert not isinstance(ei.value, RateLimitedError)


def test_retry_exhaustion_on_429_raises_rate_limited():
    fn, _ = _flaky(10, rate_limited=True)
    with pytest.raises(RateLimitedError):
        call_with_retry(fn, policy=RetryPolicy(max_attempts=2), operation="t", sleep=lambda _: None)


def test_retry_after_header_overrides_backoff():
    sleeps: list[float] = []
    fn, _ = _flaky(1, rate_limited=True, retry_after=7.0)
    call_with_retry(fn, policy=RetryPolicy(max_attempts=3), operation="t", sleep=sleeps.append)
    assert sleeps == [7.0]


def test_backoff_grows_and_is_capped():
    p = RetryPolicy(base_delay_s=1.0, max_delay_s=5.0, jitter=0.0)
    assert [p.delay_for(i) for i in (1, 2, 3, 4, 5)] == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_non_transient_errors_are_not_retried():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        call_with_retry(fn, policy=RetryPolicy(max_attempts=5), operation="t", sleep=lambda _: None)
    assert calls["n"] == 1


# --- rate limiter ----------------------------------------------------------
def test_rate_limiter_blocks_when_window_full():
    now = {"t": 0.0}
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now["t"] += s

    rl = RateLimiter(2, period_s=60, clock=lambda: now["t"], sleep=sleep)
    assert rl.acquire() == 0.0
    assert rl.acquire() == 0.0
    waited = rl.acquire()  # third call in the same window must wait for the first to expire
    assert waited == pytest.approx(60.0)
    assert slept == [pytest.approx(60.0)]
