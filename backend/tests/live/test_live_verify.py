"""Opt-in (``-m live``): the app's own connection check and minimal verification against
the real Groq / Gemini APIs, through the real provider implementations.

Cost: one model listing per provider (free) and, per catalog model, one request with
``max_tokens`` = 16 (LLM) or one short query (embedding). Runs on a temporary database.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, Settings, load_app_config
from tests.live.conftest import live_key

CFG = load_app_config(REPO_ROOT / "configs")
MODELS = [("llm", e.provider, e.model) for e in CFG.models.llm] + [
    ("embedding", e.provider, e.model) for e in CFG.models.embedding if e.provider == "gemini"
]


@pytest.fixture(scope="module")
def live_client(tmp_path_factory):
    from app.main import create_app

    s = Settings(
        allowed_hosts=["testserver"],
        env="test",
        data_dir=tmp_path_factory.mktemp("live") / "data",
        config_dir=REPO_ROOT / "configs",
        _env_file=None,
        groq_api_key=live_key("groq"),
        gemini_api_key=live_key("gemini"),
        jobs_inline=True,
        enabled_embedding_providers=["gemini"],
        enabled_llm_providers=["groq", "gemini"],
        enabled_rerankers=[],
    )
    with TestClient(create_app(s)) as c:
        yield c


@pytest.mark.live
@pytest.mark.parametrize("provider", ["groq", "gemini"])
def test_live_connection_check(live_client, provider):
    if not live_key(provider):
        pytest.skip(f"{provider} key not set")
    body = live_client.post(f"/api/providers/{provider}/check").json()
    assert body["status"] == "reachable", body.get("message")
    missing = [m for m, listed in body["models_listed"].items() if not listed]
    assert not missing, f"catalog models not offered to this key: {missing}"


@pytest.mark.live
@pytest.mark.parametrize(("kind", "provider", "model"), MODELS)
def test_live_minimal_verification(live_client, kind, provider, model):
    if not live_key(provider):
        pytest.skip(f"{provider} key not set")
    body = live_client.post(
        f"/api/providers/{provider}/verify", json={"kind": kind, "model": model}
    ).json()
    assert body["ok"] and body["verified"] and body["real_provider"], (
        body.get("code"),
        body.get("message"),
    )
    if kind == "llm":
        assert body["details"]["reply"]  # a non-empty completion
        assert body["details"]["output_tokens"] is None or body["details"]["output_tokens"] <= 16
    else:
        expected = next(e.dimension for e in CFG.models.embedding if e.model == model)
        assert body["details"]["dimension"] == expected
    status = live_client.get("/api/providers").json()
    m = next(x for x in status["models"] if (x["provider"], x["model"]) == (provider, model))
    assert m["verified"]["success_count"] >= 1
