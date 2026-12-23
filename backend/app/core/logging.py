"""Structured logging via structlog.

Request-scoped fields (request_id, path) are bound through contextvars so every
log line in a request carries them. Never log document text or API keys.
"""

from __future__ import annotations

import logging
import sys

import structlog

from app.core.secrets import redact_obj

_SENSITIVE_KEYS = {"api_key", "authorization", "gemini_api_key", "groq_api_key", "password"}


def _redact(_logger, _method, event_dict):  # noqa: ANN001 - structlog processor signature
    for key in list(event_dict):
        if key.lower() in _SENSITIVE_KEYS:
            event_dict[key] = "***"
    return event_dict


def _redact_values(_logger, _method, event_dict):  # noqa: ANN001
    """Redact secret values anywhere in the event, including formatted exceptions."""
    return {k: redact_obj(v) for k, v in event_dict.items()}


def configure_logging(level: str = "INFO", json: bool = False) -> None:
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stdout, level=log_level, force=True)

    renderer = structlog.processors.JSONRenderer() if json else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            _redact,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _redact_values,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)
