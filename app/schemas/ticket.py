from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from app.models.ticket import Ticket


class TicketCategory(StrEnum):
    BILLING = "BILLING"
    TECHNICAL_SUPPORT = "TECHNICAL_SUPPORT"
    SALES_LEAD = "SALES_LEAD"
    FEATURE_REQUEST = "FEATURE_REQUEST"
    ACCOUNT_ACCESS = "ACCOUNT_ACCESS"
    OTHER = "OTHER"


class TicketUrgency(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TicketSentiment(StrEnum):
    POSITIVE = "POSITIVE"
    NEUTRAL = "NEUTRAL"
    FRUSTRATED = "FRUSTRATED"
    ANGRY = "ANGRY"


class TicketStatus(StrEnum):
    CLASSIFIED = "CLASSIFIED"
    PENDING_MANUAL_TRIAGE = "PENDING_MANUAL_TRIAGE"


class TriageRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    source: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Origin channel of the ticket, such as support_form or email.",
    )
    sender: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Email address or identifier of the ticket sender.",
    )
    subject: str = Field(
        ...,
        min_length=1,
        max_length=255,
        description="Short title summarizing the incoming ticket.",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Full message content describing the issue or request.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional key-value metadata associated with the sender or tenant.",
    )


class LLMClassification(BaseModel):
    category: TicketCategory = Field(
        ...,
        description="Primary business category assigned to the ticket.",
    )
    urgency: TicketUrgency = Field(
        ...,
        description="Operational urgency level required for the ticket.",
    )
    sentiment: TicketSentiment = Field(
        ...,
        description="Emotional tone expressed by the sender in the message.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Concise summary of the ticket for internal routing.",
    )
    suggested_team: str = Field(
        ...,
        min_length=1,
        max_length=150,
        description="Recommended internal team responsible for handling the ticket.",
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score ranging from 0.0 to 1.0.",
    )
    action_items: list[str] = Field(
        default_factory=list,
        description="Actionable next steps recommended for the assigned team.",
    )


class TicketResponse(BaseModel):
    id: UUID = Field(..., description="Unique identifier of the persisted ticket.")
    idempotency_key: str = Field(..., description="Client-provided idempotency key.")
    status: TicketStatus = Field(..., description="Current processing status of the ticket.")
    source: str = Field(..., description="Origin channel of the ticket.")
    sender: str = Field(..., description="Sender identifier or email address.")
    subject: str = Field(..., description="Ticket subject.")
    message: str = Field(..., description="Full ticket message.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Ticket metadata.")
    classification: LLMClassification = Field(
        ...,
        description="Structured classification produced by the LLM or fallback.",
    )
    llm_model: str = Field(..., description="Identifier of the LLM model used for classification.")
    llm_latency_ms: int = Field(..., ge=0, description="LLM inference latency in milliseconds.")
    webhook_delivered: bool = Field(
        ...,
        description="Whether an alert webhook was successfully delivered.",
    )
    s3_audit_key: str | None = Field(
        default=None,
        description="Object key of the raw audit payload stored in S3 or MinIO.",
    )
    created_at: datetime = Field(..., description="UTC timestamp when the ticket was created.")

    @classmethod
    def from_orm_model(cls, ticket: Ticket) -> Self:
        return cls(
            id=ticket.id,
            idempotency_key=ticket.idempotency_key,
            status=TicketStatus(ticket.status),
            source=ticket.source,
            sender=ticket.sender,
            subject=ticket.subject,
            message=ticket.message,
            metadata=ticket.ticket_metadata,
            classification=LLMClassification(
                category=TicketCategory(ticket.category),
                urgency=TicketUrgency(ticket.urgency),
                sentiment=TicketSentiment(ticket.sentiment),
                summary=ticket.summary,
                suggested_team=ticket.suggested_team,
                confidence_score=ticket.confidence_score,
                action_items=ticket.action_items,
            ),
            llm_model=ticket.llm_model,
            llm_latency_ms=ticket.llm_latency_ms,
            webhook_delivered=ticket.webhook_delivered,
            s3_audit_key=ticket.s3_audit_key,
            created_at=ticket.created_at,
        )


class TicketListResponse(BaseModel):
    items: list[TicketResponse] = Field(..., description="Paginated list of tickets.")
    total: int = Field(..., ge=0, description="Total number of tickets matching the filter.")
    limit: int = Field(..., ge=1, description="Maximum number of items returned.")
    offset: int = Field(..., ge=0, description="Number of items skipped.")


class MetricsResponse(BaseModel):
    total_tickets: int = Field(..., ge=0, description="Total number of processed tickets.")
    by_urgency: dict[str, int] = Field(
        ...,
        description="Ticket count grouped by urgency level.",
    )
    by_category: dict[str, int] = Field(
        ...,
        description="Ticket count grouped by business category.",
    )
    avg_llm_latency_ms: float = Field(
        ...,
        ge=0.0,
        description="Average LLM inference latency in milliseconds.",
    )
    webhook_delivery_rate: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Ratio of delivered alerts among eligible HIGH and CRITICAL tickets.",
    )
