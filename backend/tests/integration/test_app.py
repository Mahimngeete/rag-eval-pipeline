from __future__ import annotations

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect

import app.db.models  # noqa: F401
from app.db.base import Base
from app.db.migrate import upgrade_to_head
from app.db.session import build_engine


def test_health_reports_components_and_hides_keys(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["components"]["database"]["status"] == "ok"
    assert body["components"]["vector_store"]["status"] == "ok"
    assert body["providers"] == {"gemini": {"configured": False}, "groq": {"configured": False}}
    assert r.headers.get("x-request-id")


def test_unknown_route_uses_error_envelope(client):
    r = client.get("/api/does-not-exist")
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "not_found" and err["request_id"]


def test_model_catalog_endpoint(client):
    r = client.get("/api/config/models")
    assert r.status_code == 200
    assert {e["provider"] for e in r.json()["embedding"]} >= {"fastembed", "gemini"}


def test_upload_limits_endpoint(client, settings):
    body = client.get("/api/config/upload").json()
    assert body["max_upload_mb"] == settings.max_upload_mb
    assert ".pdf" in body["allowed_extensions"]


def test_openapi_docs_available(client):
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200


def test_migrations_create_all_tables_and_match_models(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    upgrade_to_head(url)
    engine = build_engine(url)
    tables = set(inspect(engine).get_table_names())
    assert set(Base.metadata.tables) <= tables
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    assert diff == [], f"models drifted from migrations: {diff}"
