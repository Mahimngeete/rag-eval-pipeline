from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utcnow


class SettingOverride(Base):
    """User overrides of one editable settings section, merged over configs/*.yaml.

    Only pipeline defaults are stored here (never secrets or infrastructure settings).
    Deleting the row resets the section to the file defaults.
    """

    __tablename__ = "setting_overrides"

    section: Mapped[str] = mapped_column(String(32), primary_key=True)
    values: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class ProviderActivity(Base):
    """Outcome of real provider calls, per (kind, provider, model).

    Written only by the real provider implementations (see services/providers/activity.py),
    so a fake or test provider can never make a model look live-verified. ``kind`` is
    llm | embedding | reranker | connection (an explicit "check connection" request).
    Error messages are stored sanitised (secrets redacted, truncated).
    """

    __tablename__ = "provider_activity"
    __table_args__ = (UniqueConstraint("kind", "provider", "model", name="uq_provider_activity"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(16))
    provider: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(128), default="")
    success_count: Mapped[int] = mapped_column(Integer, default=0)
    failure_count: Mapped[int] = mapped_column(Integer, default=0)
    last_success_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_error_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )
