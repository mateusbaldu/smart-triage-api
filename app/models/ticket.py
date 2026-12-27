import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, Enum, Float, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base
from app.schemas.ticket import (
    TicketCategory,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
)


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    status: Mapped[TicketStatus] = mapped_column(
        Enum(TicketStatus, native_enum=False, create_constraint=False, length=50),
        index=True,
        nullable=False,
    )
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    sender: Mapped[str] = mapped_column(String(255), nullable=False)
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    ticket_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        default=dict,
    )
    category: Mapped[TicketCategory] = mapped_column(
        Enum(TicketCategory, native_enum=False, create_constraint=False, length=50),
        index=True,
        nullable=False,
    )
    urgency: Mapped[TicketUrgency] = mapped_column(
        Enum(TicketUrgency, native_enum=False, create_constraint=False, length=20),
        index=True,
        nullable=False,
    )
    sentiment: Mapped[TicketSentiment] = mapped_column(
        Enum(TicketSentiment, native_enum=False, create_constraint=False, length=20),
        nullable=False,
    )
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    suggested_team: Mapped[str] = mapped_column(String(150), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    action_items: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
        default=list,
    )
    llm_model: Mapped[str] = mapped_column(String(150), nullable=False)
    llm_latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    webhook_delivered: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )
    s3_audit_key: Mapped[str | None] = mapped_column(
        String(512),
        nullable=True,
        default=None,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        index=True,
    )
