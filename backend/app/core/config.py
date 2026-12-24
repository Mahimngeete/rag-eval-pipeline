"""Application configuration.

Two layers:
* ``Settings``  - infrastructure + secrets, read from environment variables / ``.env``.
* ``AppConfig`` - model catalogs, presets and pricing, read from ``configs/*.yaml``.

Nothing about which models exist is hardcoded in Python; it lives in YAML.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Environment-driven settings. Secrets are ``SecretStr`` so they never print."""

    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        env_prefix="RAGBENCH_",
        extra="ignore",
        populate_by_name=True,
    )

    env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    log_json: bool = False

    data_dir: Path = REPO_ROOT / "data"
    config_dir: Path = REPO_ROOT / "configs"
    database_url: str | None = None  # defaults to sqlite file inside data_dir
    auto_migrate: bool = True

    # Host headers the API answers to. The API has no login, so a web page must not be able to
    # reach it through a domain name that resolves to this computer (DNS rebinding).
    allowed_hosts: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1"]
    )
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"]
    )

    max_upload_mb: int = Field(25, ge=1)
    max_files_per_upload: int = Field(20, ge=1)
    preview_max_chunks: int = Field(2000, ge=1)  # longer previews are truncated (flagged)

    job_workers: int = Field(2, ge=1)
    jobs_inline: bool = False  # run background jobs synchronously (tests)

    # Embeddings
    embedding_device: Literal["cpu", "cuda"] = "cpu"  # never falls back silently
    enabled_embedding_providers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["fastembed", "sentence_transformers", "gemini"]
    )
    embedding_cache_enabled: bool = True
    local_embedding_batch_size: int = Field(32, ge=1)
    gemini_embedding_batch_size: int = Field(100, ge=1)
    index_batch_size: int = Field(64, ge=1)  # chunks per embed+store step (progress granularity)

    # Generation + reranking
    enabled_llm_providers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["groq", "gemini"]
    )
    enabled_rerankers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["cross_encoder"]
    )
    reranker_device: Literal["cpu", "cuda"] = "cpu"
    reranker_batch_size: int = Field(32, ge=1)

    allowed_extensions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [".pdf", ".txt", ".docx", ".md"]
    )

    # Provider secrets (no prefix, conventional names).
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")

    # Reliability knobs for external calls.
    request_timeout_s: float = Field(60.0, gt=0)
    max_retries: int = Field(5, ge=1)  # attempts in total, including the first one
    retry_base_delay_s: float = Field(1.0, ge=0)
    retry_max_delay_s: float = Field(30.0, ge=0)

    @field_validator(
        "allowed_hosts",
        "cors_origins",
        "allowed_extensions",
        "enabled_embedding_providers",
        "enabled_llm_providers",
        "enabled_rerankers",
        mode="before",
    )
    @classmethod
    def _split_csv(cls, v: Any) -> Any:
        """Accept either a JSON list or a comma-separated string from the environment."""
        if isinstance(v, str):
            if v.strip().startswith("["):
                return json.loads(v)
            return [item.strip() for item in v.split(",") if item.strip()]
        return v

    @field_validator("gemini_api_key", "groq_api_key", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, v: Any) -> Any:
        """An empty or whitespace-only key (e.g. ``GROQ_API_KEY=`` during rotation) is unset.

        Surrounding whitespace and quotes are stripped so a pasted key works as typed.
        """
        if isinstance(v, SecretStr):
            v = v.get_secret_value()
        if isinstance(v, str):
            v = v.strip().strip('"').strip("'").strip()
            return v or None
        return v

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def model_cache_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'ragbench.db').as_posix()}"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.upload_dir, self.chroma_dir, self.model_cache_dir):
            d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# YAML-driven catalog configuration
# ---------------------------------------------------------------------------


class ModelEntry(BaseModel):
    provider: str
    model: str
    label: str | None = None
    dimension: int | None = None  # embeddings only
    params: dict[str, Any] = Field(default_factory=dict)


class ModelCatalog(BaseModel):
    llm: list[ModelEntry] = Field(default_factory=list)
    embedding: list[ModelEntry] = Field(default_factory=list)
    reranker: list[ModelEntry] = Field(default_factory=list)
    defaults: dict[str, str] = Field(default_factory=dict)


class PriceEntry(BaseModel):
    provider: str
    model: str
    input_per_million: float | None = None
    output_per_million: float | None = None


class AppConfig(BaseModel):
    models: ModelCatalog
    presets: dict[str, Any] = Field(default_factory=dict)
    pricing: list[PriceEntry] = Field(default_factory=list)

    def price_for(self, provider: str, model: str) -> PriceEntry | None:
        for p in self.pricing:
            if p.provider == provider and p.model == model:
                return p
        return None


def _load_yaml(path: Path) -> Any:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_app_config(config_dir: Path) -> AppConfig:
    pricing_raw = _load_yaml(config_dir / "pricing.yaml")
    return AppConfig(
        models=ModelCatalog.model_validate(_load_yaml(config_dir / "models.yaml")),
        presets=_load_yaml(config_dir / "presets.yaml"),
        pricing=[PriceEntry.model_validate(p) for p in pricing_raw.get("prices", [])],
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_app_config() -> AppConfig:
    return load_app_config(get_settings().config_dir)
