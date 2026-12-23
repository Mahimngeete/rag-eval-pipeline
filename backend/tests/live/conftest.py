"""Opt-in live tests (``-m live``): keys come from the process environment or the repo
``.env`` - the same sources the backend uses. Values are never printed."""

from __future__ import annotations

import os

from app.core.config import Settings


def live_key(provider: str) -> str | None:
    """The configured key for ``groq`` / ``gemini`` (environment first, then ``.env``)."""
    env = f"{provider.upper()}_API_KEY"
    value = (os.environ.get(env) or "").strip()
    if value:
        return value
    secret = getattr(Settings(), f"{provider}_api_key")  # reads .env; blank counts as unset
    return secret.get_secret_value() if secret else None
