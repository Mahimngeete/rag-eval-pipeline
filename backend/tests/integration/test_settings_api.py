"""Settings: editable pipeline defaults over configs/*.yaml, validation, persistence,
read-only infrastructure, pricing and secrets (never returned)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings

SECRET_GEMINI = "gem-test-SECRET-value-123"
SECRET_GROQ = "gsk_test_SECRET_value_456"


def with_keys(settings: Settings) -> Settings:
    """Keys set, providers disabled: nothing can be called, but "configured" is true."""
    return settings.model_copy(
        update={"gemini_api_key": SecretStr(SECRET_GEMINI), "groq_api_key": SecretStr(SECRET_GROQ)}
    )


def app_client(settings: Settings) -> TestClient:
    from app.main import create_app

    return TestClient(create_app(settings))


def test_settings_payload_and_no_secrets(settings):
    with app_client(with_keys(settings)) as c:
        r = c.get("/api/settings")
        assert r.status_code == 200
        body = r.json()
        assert SECRET_GEMINI not in r.text and SECRET_GROQ not in r.text
        for path in ("/api/health", "/api/providers", "/api/overview", "/api/rag/options"):
            text = c.get(path).text
            assert SECRET_GEMINI not in text and SECRET_GROQ not in text, path
    assert {x["env"]: x["configured"] for x in body["secrets"]} == {
        "GEMINI_API_KEY": True,
        "GROQ_API_KEY": True,
    }
    assert set(body["sections"]) == {
        "models",
        "retrieval",
        "generation",
        "conversation",
        "evaluation",
        "chunking",
    }
    retrieval = body["sections"]["retrieval"]
    assert retrieval["values"] == retrieval["file_defaults"]
    assert retrieval["overridden"] == []
    assert body["sections"]["chunking"]["values"]["default_strategy"] == "fixed"
    infra = {x["env"]: x["value"] for x in body["infrastructure"]}
    assert infra["RAGBENCH_EMBEDDING_DEVICE"] == "cpu"
    # Prices are never invented: an empty pricing.yaml means n/a for API models.
    statuses = {(p["provider"], p["model"]): p["status"] for p in body["pricing"]}
    assert statuses[("groq", "openai/gpt-oss-120b")] == "n/a"
    assert statuses[("fastembed", "BAAI/bge-small-en-v1.5")] == "local"
    assert all(p["input_per_million"] is None for p in body["pricing"])
    assert body["dependencies"]["fastapi"]


def test_update_applies_everywhere_and_persists(settings):
    with app_client(settings) as c:
        r = c.put("/api/settings/retrieval", json={"values": {"top_k": 8, "hybrid": {"rrf_k": 30}}})
        assert r.status_code == 200, r.text
        sec = r.json()["sections"]["retrieval"]
        assert sec["values"]["top_k"] == 8 and sec["values"]["hybrid"]["rrf_k"] == 30
        assert sec["overridden"] == ["hybrid.rrf_k", "top_k"]
        assert sec["file_defaults"]["top_k"] == 5
        # Every consumer of defaults follows: the Playground options here.
        defaults = c.get("/api/rag/options").json()["defaults"]["retrieval"]
        assert defaults["top_k"] == 8 and defaults["rrf_k"] == 30

        c.put("/api/settings/models", json={"values": {"judge": "groq/openai/gpt-oss-20b"}})
        assert c.get("/api/evaluation/options").json()["default_judge"] == (
            "groq/openai/gpt-oss-20b"
        )
        c.put(
            "/api/settings/evaluation",
            json={"values": {"k_values": [1, 2], "judge_max_tokens": 1024}},
        )
        opts = c.get("/api/evaluation/options").json()
        assert opts["default_k_values"] == [1, 2]
        assert opts["default_judge_settings"] == {"temperature": 0.0, "max_tokens": 1024}

        c.put(
            "/api/settings/chunking",
            json={"values": {"default_strategy": "large", "fixed": {"chunk_size": 500}}},
        )
        strategies = c.get("/api/chunks/strategies").json()
        assert strategies["default_strategy"] == "large"
        fixed = next(s for s in strategies["strategies"] if s["name"] == "fixed")
        assert fixed["defaults"]["chunk_size"] == 500

    # A restart keeps the overrides (stored in SQLite, not in memory).
    with app_client(settings) as c:
        sections = c.get("/api/settings").json()["sections"]
        assert sections["retrieval"]["values"]["top_k"] == 8
        assert sections["models"]["values"]["judge"] == "groq/openai/gpt-oss-20b"
        assert sections["chunking"]["values"]["default_strategy"] == "large"


def test_values_equal_to_file_default_are_not_stored_and_reset(settings):
    with app_client(settings) as c:
        c.put("/api/settings/generation", json={"values": {"temperature": 0.4}})
        sec = c.put("/api/settings/generation", json={"values": {"temperature": 0.0}}).json()
        assert sec["sections"]["generation"]["overridden"] == []  # back to the file value

        c.put("/api/settings/generation", json={"values": {"max_tokens": 512}})
        r = c.delete("/api/settings/generation")
        assert r.status_code == 200
        gen = r.json()["sections"]["generation"]
        assert gen["values"]["max_tokens"] == gen["file_defaults"]["max_tokens"] == 1024
        assert gen["overridden"] == [] and gen["updated_at"] is None


def test_invalid_updates_are_rejected_and_nothing_changes(settings):
    with app_client(settings) as c:
        cases = [
            ("retrieval", {"top_k": 30, "candidate_k": 20}, "invalid_retrieval_config"),
            ("retrieval", {"top_k": 0}, "invalid_retrieval_config"),
            ("retrieval", {"method": "magic"}, "invalid_retrieval_config"),
            ("retrieval", {"distance_metric": "l2"}, "setting_not_editable"),
            ("generation", {"prompt_version": "mine"}, "setting_not_editable"),
            ("generation", {"temperature": 5}, "invalid_generation_config"),
            ("models", {"llm": "groq/not-a-model"}, "setting_model_unknown"),
            ("models", {"embedding": "groq/openai/gpt-oss-120b"}, "setting_model_unknown"),
            (
                "chunking",
                {"fixed": {"chunk_size": 100, "chunk_overlap": 200}},
                "invalid_chunking_config",
            ),
            ("chunking", {"default_strategy": "magic"}, "invalid_chunking_config"),
            ("chunking", {"semantic": {"embedding": {"provider": "x"}}}, "setting_not_editable"),
            ("evaluation", {"k_values": [0]}, "invalid_evaluation_config"),
            ("evaluation", {"judge_temperature": 3}, "invalid_evaluation_config"),
            ("rate_limits", {"groq": 1000}, "unknown_settings_section"),
        ]
        before = c.get("/api/settings").json()["sections"]
        for section, values, code in cases:
            r = c.put(f"/api/settings/{section}", json={"values": values})
            assert r.status_code == 422, (section, values, r.text)
            assert r.json()["error"]["code"] == code, (section, values, r.json())
        assert c.get("/api/settings").json()["sections"] == before
        assert c.put("/api/settings/retrieval", json={}).status_code == 422  # body required


def test_evaluation_defaults_feed_new_experiments(settings):
    """Experiments created without explicit k / judge settings take the edited defaults and
    store them resolved (so later edits never change an existing experiment)."""
    from app.main import create_app
    from tests.fakes.providers import HashingEmbeddingProvider, JudgeLLM
    from tests.integration.test_experiments_api import make_dataset
    from tests.integration.test_rag_api import PAGES, index, upload

    app = create_app(settings)
    app.state.embedding_registry.register(
        "fake", lambda e: HashingEmbeddingProvider(64, model=e.model), require_catalog=False
    )
    app.state.llm_registry.register(
        "fake", lambda e: JudgeLLM(model=e.model), require_catalog=False
    )
    with TestClient(app) as c:
        doc = upload(c, "policy.pdf", PAGES)
        iid = index(c, doc["id"])
        ds = make_dataset(c, doc["id"])
        c.put(
            "/api/settings/evaluation",
            json={"values": {"k_values": [1, 3], "judge_temperature": 0.2}},
        )
        body = {"dataset_id": ds, "index_id": iid, "retrieval": {"rerank": {"enabled": False}}}
        exp = c.post("/api/experiments", json={"name": "r", "mode": "retrieval", **body}).json()
        assert exp["configuration"]["k_values"] == [1, 3]
        e2e = c.post(
            "/api/experiments",
            json={
                "name": "e",
                **body,
                "generation": {"provider": "fake", "model": "gen"},
                "judge": {"provider": "fake", "model": "judge"},
            },
        ).json()
        assert e2e["configuration"]["judge"]["temperature"] == 0.2
        assert e2e["configuration"]["judge"]["max_tokens"] == 2048
        c.put("/api/settings/evaluation", json={"values": {"k_values": [5]}})
        again = c.get(f"/api/experiments/{exp['id']}").json()
        assert again["configuration"]["k_values"] == [1, 3]  # frozen
