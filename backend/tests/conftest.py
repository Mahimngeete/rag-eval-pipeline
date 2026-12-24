from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import REPO_ROOT, Settings
from tests.fakes.providers import HashingEmbeddingProvider


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Isolated settings: temp data dir, real configs/, no provider keys, inline jobs."""
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        config_dir=REPO_ROOT / "configs",
        gemini_api_key=None,
        groq_api_key=None,
        jobs_inline=True,
        max_upload_mb=2,
        allowed_hosts=["testserver"],  # the host name TestClient sends
        # No real model providers in tests: nothing downloads, nothing calls an API.
        enabled_embedding_providers=[],
        enabled_llm_providers=[],
        enabled_rerankers=[],
        _env_file=None,  # don't read the developer's .env during tests
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    from app.main import create_app

    with TestClient(create_app(settings)) as c:
        yield c


@pytest.fixture
def client_with_fake_embeddings(settings: Settings) -> Iterator[TestClient]:
    """App whose embedding registry serves the deterministic fake as provider 'fake'."""
    from app.main import create_app

    app = create_app(settings)
    app.state.embedding_registry.register(
        "fake", lambda e: HashingEmbeddingProvider(256, model=e.model), require_catalog=False
    )
    with TestClient(app) as c:
        yield c
