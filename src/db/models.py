"""Core tables (Part 2): shipments, conversations, messages, timeline_events,
tms_writes (idempotency ledger), tms_rate_limit_hits (shared limiter).

JSON/UUID columns use SQLAlchemy generic types with PostgreSQL variants
(JSONB / native UUID on Neon, portable types elsewhere for tests).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONBType = JSON().with_variant(JSONB, "postgresql")

SHIPMENT_STATUSES = (
    "OPEN",
    "RESCHEDULED",
    "ADDRESS_UPDATED",
    "RTO_CONFIRMED",
    "OPTED_OUT",
)
TIMELINE_ACTORS = ("system", "agent", "customer", "human_ops", "tms")


class Base(DeclarativeBase):
    pass


class Shipment(Base):
    __tablename__ = "shipments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('OPEN','RESCHEDULED','ADDRESS_UPDATED','RTO_CONFIRMED','OPTED_OUT')",
            name="ck_shipments_status",
        ),
        Index("ix_shipments_status", "status"),
        Index("ix_shipments_failure_reason", "failure_reason"),
        Index("ix_shipments_status_awb", "status", "awb"),
        Index("ix_shipments_reason_awb", "failure_reason", "awb"),
        Index("ix_shipments_brand_awb", "brand_id", "awb"),
    )

    awb: Mapped[str] = mapped_column(String, primary_key=True)
    brand_id: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    failure_reason: Mapped[str | None] = mapped_column(String, nullable=True)
    status: Mapped[str] = mapped_column(String, nullable=False, default="OPEN")
    customer_name: Mapped[str | None] = mapped_column(String, nullable=True)
    customer_phone: Mapped[str | None] = mapped_column(String, nullable=True)
    address: Mapped[str | None] = mapped_column(Text, nullable=True)
    city: Mapped[str | None] = mapped_column(String, nullable=True)
    landmark: Mapped[str | None] = mapped_column(String, nullable=True)
    pincode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    human_takeover: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reminder_sent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid.uuid4
    )
    awb: Mapped[str] = mapped_column(
        String, ForeignKey("shipments.awb", ondelete="CASCADE"), nullable=False, index=True
    )
    language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    channel: Mapped[str] = mapped_column(String, nullable=False, default="web")
    # Per-tenant TMS key for eval-hook conversations (sandbox keys only); never log it.
    tms_api_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Stateful pending proposal (action + structured payload) for the adaptive agent.
    state: Mapped[dict | None] = mapped_column("state", JSONBType, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint(
            "sender IN ('customer','agent','human_ops')", name="ck_messages_sender"
        ),
        Index("ix_messages_conversation_id", "conversation_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    sender: Mapped[str] = mapped_column(String, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class TimelineEvent(Base):
    """M4 per-shipment audit log. Column is named `metadata` in SQL;
    the attribute is `event_metadata` (SQLAlchemy reserves `metadata`)."""

    __tablename__ = "timeline_events"
    __table_args__ = (
        Index("ix_timeline_awb_created", "awb", "created_at"),
        Index("ix_timeline_event_type_awb", "event_type", "awb"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    awb: Mapped[str] = mapped_column(
        String, ForeignKey("shipments.awb", ondelete="CASCADE"), nullable=False
    )
    event_type: Mapped[str] = mapped_column(String, nullable=False, index=True)
    actor: Mapped[str] = mapped_column(String, nullable=False)
    event_metadata: Mapped[dict] = mapped_column(
        "metadata", JSONBType, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class TmsWrite(Base):
    """M2 idempotency ledger: one row per deterministic idempotency key."""

    __tablename__ = "tms_writes"

    idempotency_key: Mapped[str] = mapped_column(String, primary_key=True)
    awb: Mapped[str] = mapped_column(
        String, ForeignKey("shipments.awb", ondelete="CASCADE"), nullable=False, index=True
    )
    action: Mapped[str] = mapped_column(String, nullable=False)
    payload: Mapped[dict] = mapped_column(JSONBType, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(
        String, nullable=False, default="PENDING"
    )  # PENDING | SUCCEEDED | FAILED
    result: Mapped[dict | None] = mapped_column(JSONBType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class TmsRateLimitHit(Base):
    """Shared sliding-window limiter backing table (all serverless instances)."""

    __tablename__ = "tms_rate_limit_hits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
