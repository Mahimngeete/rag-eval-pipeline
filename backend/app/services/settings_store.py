"""Editable pipeline defaults: SQLite overrides merged over configs/*.yaml.

The YAML files stay the baseline (and the documentation of every default). Settings
edits are stored per section as a minimal override (keys equal to the file value are
pruned, so later file edits still apply) and merged into the ``AppConfig`` that every
route already receives through ``get_app_config``. Nothing else reads defaults, so the
Playground, Chunk Explorer, indexing and new experiments all follow the edited values.
Existing experiments are unaffected: they store their fully resolved configuration.

Only pipeline defaults are editable. Infrastructure (device, batch sizes, enabled
providers, rate limits) and secrets stay in the environment / YAML and are read-only.
"""

from __future__ import annotations

import copy
import threading
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import AppConfig
from app.core.errors import ValidationFailedError
from app.core.model_registry import split_ref
from app.db.models.settings import SettingOverride
from app.schemas.evaluation import validate_k_values
from app.services.chunking.params import PARAM_MODELS, resolve_params
from app.services.rag.pipeline import resolve_generation_config
from app.services.retrieval.service import resolve_retrieval_config

DEFAULT_CHUNKING_KEY = "default_chunking_strategy"
MODEL_KEYS = ("llm", "judge", "reranker", "embedding")

# Editable keys per section (dotted for nested values). Anything else is rejected.
EDITABLE: dict[str, set[str]] = {
    "models": set(MODEL_KEYS),
    "retrieval": {
        "method",
        "top_k",
        "candidate_k",
        "similarity_threshold",
        "hybrid.rrf_k",
        "hybrid.dense_weight",
        "hybrid.bm25_weight",
        "rerank.enabled",
        "rerank.candidate_count",
    },
    "generation": {"temperature", "max_tokens", "max_context_chars"},
    "conversation": {"query_rewrite", "history_turns"},
    "evaluation": {"k_values", "judge_temperature", "judge_max_tokens"},
    "chunking": {"default_strategy"}
    | {f"{s}.{f}" for s, m in PARAM_MODELS.items() for f in m.model_fields if f != "embedding"},
}
SECTIONS = tuple(EDITABLE)


class _EvaluationDefaults(BaseModel):
    k_values: list[int]
    judge_temperature: float = Field(ge=0, le=1)
    judge_max_tokens: int = Field(ge=256, le=8192)


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out |= _flatten(v, f"{key}.")
        else:
            out[key] = v
    return out


def _unflatten(flat: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, v in flat.items():
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = v
    return out


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class ConfigStore:
    """Holds the file config and the overrides; ``effective()`` is what routes receive."""

    def __init__(self, base: AppConfig) -> None:
        self.base = base
        self._overrides: dict[str, dict[str, Any]] = {}
        self._updated: dict[str, datetime] = {}
        self._effective: AppConfig | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    def load(self, session: Session) -> None:
        rows = session.scalars(select(SettingOverride)).all()
        with self._lock:
            self._overrides = {
                r.section: dict(r.values or {}) for r in rows if r.section in EDITABLE
            }
            self._updated = {r.section: r.updated_at for r in rows}
            self._effective = None
        # A file edit can make a stored override invalid; fail loudly at startup rather than
        # serve a configuration nobody can see is broken.
        try:
            self._validate(self._build(self._overrides))
        except ValidationFailedError as exc:
            raise RuntimeError(
                f"Stored settings overrides are invalid against configs/*.yaml: {exc}. "
                "Reset them in Settings or delete rows from the setting_overrides table."
            ) from exc

    # ------------------------------------------------------------------ views
    def effective(self) -> AppConfig:
        with self._lock:
            if self._effective is None:
                self._effective = self._build(self._overrides)
            return self._effective

    def section_values(self, cfg: AppConfig, section: str) -> dict[str, Any]:
        if section == "models":
            return {k: cfg.models.defaults.get(k) for k in MODEL_KEYS}
        if section == "chunking":
            # Resolved parameters (YAML + model defaults), so every editable value is shown.
            strategies = cfg.presets.get("chunking") or {}
            out: dict[str, Any] = {
                "default_strategy": cfg.presets.get(DEFAULT_CHUNKING_KEY, "fixed")
            }
            for s in PARAM_MODELS:
                try:
                    params = resolve_params(
                        s, None, cfg.presets, cfg.models.defaults.get("embedding")
                    ).model_dump(exclude={"embedding"})
                except (ValueError, ValidationError):
                    params = copy.deepcopy(strategies.get(s) or {})
                out[s] = params
            return out
        return copy.deepcopy(cfg.presets.get(section) or {})

    def describe(self) -> dict[str, Any]:
        eff = self.effective()
        out = {}
        for section in SECTIONS:
            over = self._overrides.get(section, {})
            out[section] = {
                "values": self.section_values(eff, section),
                "file_defaults": self.section_values(self.base, section),
                "overridden": sorted(_flatten(over)),
                "editable": sorted(EDITABLE[section]),
                "updated_at": self._updated.get(section) if over else None,
            }
        return out

    # ------------------------------------------------------------------ changes
    def update(self, session: Session, section: str, values: dict[str, Any]) -> None:
        self._check_section(section)
        flat = _flatten(values)
        unknown = sorted(k for k in flat if k not in EDITABLE[section])
        if unknown:
            raise ValidationFailedError(
                f"Not editable in '{section}': {', '.join(unknown)}",
                code="setting_not_editable",
                details={"section": section, "keys": unknown},
            )
        file_flat = _flatten(self.section_values(self.base, section))
        merged = {**_flatten(self._overrides.get(section, {})), **flat}
        pruned = {k: v for k, v in merged.items() if file_flat.get(k, object()) != v}
        candidate = {**self._overrides, section: _unflatten(pruned)}
        if not pruned:
            candidate.pop(section)
        self._validate(self._build(candidate))
        self._persist(session, section, candidate.get(section))
        with self._lock:
            self._overrides = candidate
            self._effective = None

    def reset(self, session: Session, section: str) -> None:
        self._check_section(section)
        candidate = {k: v for k, v in self._overrides.items() if k != section}
        self._validate(self._build(candidate))  # e.g. models reset vs retrieval override
        self._persist(session, section, None)
        with self._lock:
            self._overrides = candidate
            self._effective = None

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _check_section(section: str) -> None:
        if section not in EDITABLE:
            raise ValidationFailedError(
                f"Unknown settings section '{section}'",
                code="unknown_settings_section",
                details={"sections": list(SECTIONS)},
            )

    def _persist(self, session: Session, section: str, values: dict[str, Any] | None) -> None:
        row = session.get(SettingOverride, section)
        if values is None:
            if row is not None:
                session.delete(row)
            self._updated.pop(section, None)
        else:
            if row is None:
                row = SettingOverride(section=section, values=values)
                session.add(row)
            else:
                row.values = values
            session.flush()
            self._updated[section] = row.updated_at
        session.commit()

    def _build(self, overrides: dict[str, dict[str, Any]]) -> AppConfig:
        presets = copy.deepcopy(self.base.presets)
        defaults = dict(self.base.models.defaults)
        for section, over in overrides.items():
            if section == "models":
                defaults.update(over)
            elif section == "chunking":
                over = dict(over)
                if "default_strategy" in over:
                    presets[DEFAULT_CHUNKING_KEY] = over.pop("default_strategy")
                presets["chunking"] = _deep_merge(presets.get("chunking") or {}, over)
            else:
                presets[section] = _deep_merge(presets.get(section) or {}, over)
        models = self.base.models.model_copy(update={"defaults": defaults})
        return self.base.model_copy(update={"presets": presets, "models": models})

    def _validate(self, cfg: AppConfig) -> None:
        d = cfg.models.defaults
        catalog = {
            "llm": cfg.models.llm,
            "judge": cfg.models.llm,
            "reranker": cfg.models.reranker,
            "embedding": cfg.models.embedding,
        }
        for key in MODEL_KEYS:
            ref = split_ref(d.get(key))
            if ref is None:
                continue
            if not any((e.provider, e.model) == ref for e in catalog[key]):
                raise ValidationFailedError(
                    f"Default {key} '{d.get(key)}' is not in configs/models.yaml",
                    code="setting_model_unknown",
                    details={"key": key, "value": d.get(key)},
                )
        resolve_retrieval_config(cfg.presets, None, d.get("reranker"))
        if split_ref(d.get("llm")):
            resolve_generation_config(cfg.presets, None, d.get("llm"))
        strategy = cfg.presets.get(DEFAULT_CHUNKING_KEY, "fixed")
        if strategy not in PARAM_MODELS:
            raise ValidationFailedError(
                f"Unknown chunking strategy '{strategy}'", code="invalid_chunking_config"
            )
        for name in PARAM_MODELS:
            try:
                resolve_params(name, None, cfg.presets, d.get("embedding"))
            except (ValueError, ValidationError) as exc:
                raise ValidationFailedError(
                    f"Invalid {name} chunking defaults",
                    code="invalid_chunking_config",
                    details={"error": str(exc)},
                ) from exc
        ev = {
            "k_values": [1, 3, 5, 10],
            "judge_temperature": 0.0,
            "judge_max_tokens": 2048,
            **(cfg.presets.get("evaluation") or {}),
        }
        try:
            parsed = _EvaluationDefaults.model_validate(ev)
            validate_k_values(parsed.k_values)
        except (ValueError, ValidationError) as exc:
            raise ValidationFailedError(
                "Invalid evaluation defaults",
                code="invalid_evaluation_config",
                details={"error": str(exc)},
            ) from exc
