"""FastAPI application factory."""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app import __version__
from app.api.routes import (
    chunks,
    documents,
    evaluation,
    health,
    indexes,
    jobs,
    overview,
    providers,
    rag,
)
from app.api.routes import config as config_routes
from app.api.routes import settings as settings_routes
from app.api.routes.documents import submit_processing
from app.core.config import Settings, get_app_config, get_settings, load_app_config
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.secrets import register as register_secrets
from app.db.migrate import upgrade_to_head
from app.db.session import get_sessionmaker, init_engine
from app.services.embeddings.cache import EmbeddingCache
from app.services.embeddings.setup import build_embedding_registry
from app.services.experiments.service import mark_interrupted_runs
from app.services.generation.setup import build_llm_registry, build_reranker_registry
from app.services.indexing.service import mark_interrupted_indexing
from app.services.ingestion.service import documents_needing_processing
from app.services.jobs.runner import JobRunner, mark_interrupted_jobs
from app.services.providers.activity import ActivityRecorder
from app.services.settings_store import ConfigStore
from app.services.vectorstore.chroma import VectorStore
from app.services.vectorstore.chroma_health import check_chroma

log = structlog.get_logger(__name__)

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
# The API serves JSON and stored documents: no sniffing, no framing, no referrer leaks.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app_: FastAPI) -> AsyncIterator[None]:
        settings.ensure_dirs()
        db_url = settings.resolved_database_url
        if settings.auto_migrate:
            upgrade_to_head(db_url)
        init_engine(db_url)
        sf = get_sessionmaker()

        runner = JobRunner(sf, max_workers=settings.job_workers, inline=settings.jobs_inline)
        app_.state.job_runner = runner
        interrupted = mark_interrupted_jobs(sf)
        interrupted_indexing = mark_interrupted_indexing(sf)
        interrupted_runs = mark_interrupted_runs(sf)
        with sf() as s:
            app_.state.config_store.load(s)
        if settings.embedding_cache_enabled:
            app_.state.embedding_registry.attach_cache(EmbeddingCache(sf))
        app_.state.vector_store = VectorStore(str(settings.chroma_dir))
        # Documents a previous process left unprocessed are simply processed again
        # (idempotent: pages and chunks are replaced).
        with sf() as s:
            pending = documents_needing_processing(s)
        for doc_id in pending:
            submit_processing(runner, settings, doc_id)

        # Warm the Chroma client (first open is slow); report, don't crash, if it fails.
        chroma = check_chroma(settings.chroma_dir)
        log.info(
            "startup",
            env=settings.env,
            version=__version__,
            vector_store=chroma["status"],
            interrupted_jobs=interrupted,
            interrupted_indexing=interrupted_indexing,
            interrupted_runs=interrupted_runs,
            embedding_providers=app_.state.embedding_registry.providers,
            llm_providers=app_.state.llm_registry.providers,
            rerankers=app_.state.reranker_registry.providers,
            resumed_documents=len(pending),
        )
        yield
        runner.shutdown()
        app_.state.activity.flush()
        log.info("shutdown")

    app = FastAPI(
        title="RAGBench API",
        version=__version__,
        description="RAG Evaluation & Benchmarking Platform",
        lifespan=lifespan,
        docs_url="/docs",
        openapi_url="/openapi.json",
    )
    app.dependency_overrides[get_settings] = lambda: settings
    # Created here (not in lifespan) so callers/tests can register providers before startup.
    app_config = load_app_config(settings.config_dir)
    # Pipeline defaults = YAML + overrides edited in Settings (loaded from the DB at startup).
    store = ConfigStore(app_config)
    app.state.config_store = store
    secrets = [s.get_secret_value() for s in (settings.gemini_api_key, settings.groq_api_key) if s]
    register_secrets(*secrets)  # redacted from logs, API errors and stored error messages
    recorder = ActivityRecorder(secrets=secrets)
    app.state.activity = recorder
    app.state.embedding_registry = build_embedding_registry(settings, app_config, recorder)
    app.state.llm_registry = build_llm_registry(settings, app_config, recorder)
    app.state.reranker_registry = build_reranker_registry(settings, app_config, recorder)
    app.dependency_overrides[get_app_config] = store.effective

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # noqa: ANN001, ANN202
        # A client-supplied id is reused only if it is short and plain (it is logged + echoed).
        supplied = request.headers.get("x-request-id") or ""
        request_id = supplied if _REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        log.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            duration_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        return response

    register_exception_handlers(app)
    app.include_router(health.router, prefix="/api")
    app.include_router(config_routes.router, prefix="/api")
    app.include_router(documents.router, prefix="/api")
    app.include_router(chunks.router, prefix="/api")
    app.include_router(indexes.router, prefix="/api")
    app.include_router(jobs.router, prefix="/api")
    app.include_router(rag.router, prefix="/api")
    app.include_router(evaluation.router, prefix="/api")
    app.include_router(settings_routes.router, prefix="/api")
    app.include_router(providers.router, prefix="/api")
    app.include_router(overview.router, prefix="/api")
    return app


app = create_app()
