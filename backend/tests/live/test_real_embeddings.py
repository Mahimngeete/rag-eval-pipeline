"""Opt-in checks against real models / APIs.

uv run pytest -m models   # downloads + runs the catalog's local models on CPU
uv run pytest -m live     # calls Gemini (GEMINI_API_KEY from the environment or .env)
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.config import REPO_ROOT, Settings, load_app_config
from app.services.embeddings.setup import build_embedding_registry
from tests.live.conftest import live_key


def _registry(tmp_path, providers: list[str], gemini_key: str | None = None):
    s = Settings(
        env="test",
        data_dir=tmp_path,
        config_dir=REPO_ROOT / "configs",
        enabled_embedding_providers=providers,
        gemini_api_key=gemini_key,
        _env_file=None,
    )
    s.ensure_dirs()
    return build_embedding_registry(s, load_app_config(s.config_dir))


def _check_semantics(p) -> None:
    docs = p.embed_documents(
        [
            "Refunds are issued within 14 days of a returned purchase.",
            "The Eiffel Tower is located in Paris, France.",
        ]
    )
    q = p.embed_query("How long does a refund take?")
    assert len(q) == p.spec.dimension and all(len(d) == p.spec.dimension for d in docs)
    sims = [float(np.dot(q, d)) for d in docs]
    assert sims[0] > sims[1]  # the related passage is closer
    assert abs(np.linalg.norm(q) - 1) < 1e-5


@pytest.mark.models
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("fastembed", "BAAI/bge-small-en-v1.5"),
        ("sentence_transformers", "sentence-transformers/all-MiniLM-L6-v2"),
    ],
)
def test_local_models_on_cpu(tmp_path, provider, model):
    _check_semantics(_registry(tmp_path, [provider]).get(provider, model))


@pytest.mark.live
def test_gemini_live(tmp_path):
    key = live_key("gemini")
    if not key:
        pytest.skip("GEMINI_API_KEY not set")
    _check_semantics(_registry(tmp_path, ["gemini"], key).get("gemini", "gemini-embedding-001"))
