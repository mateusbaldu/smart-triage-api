from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.models.ticket import Ticket
from app.schemas.ticket import (
    LLMClassification,
    MetricsResponse,
    TicketCategory,
    TicketListResponse,
    TicketResponse,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
    TriageRequest,
)


def test_triage_request_strips_whitespace_and_defaults_metadata() -> None:
    payload = TriageRequest(
        source="  support_form  ",
        sender="  carlos@empresa.com  ",
        subject="  Sistema fora do ar  ",
        message="  Nao conseguimos emitir notas fiscais.  ",
    )

    assert payload.source == "support_form"
    assert payload.sender == "carlos@empresa.com"
    assert payload.subject == "Sistema fora do ar"
    assert payload.message == "Nao conseguimos emitir notas fiscais."
    assert payload.metadata == {}


def test_triage_request_rejects_empty_and_oversized_fields() -> None:
    with pytest.raises(ValidationError):
        TriageRequest(
            source="   ",
            sender="carlos@empresa.com",
            subject="Subject",
            message="Message",
        )

    with pytest.raises(ValidationError):
        TriageRequest(
            source="support_form",
            sender="carlos@empresa.com",
            subject="x" * 256,
            message="Message",
        )

    with pytest.raises(ValidationError):
        TriageRequest(
            source="support_form",
            sender="carlos@empresa.com",
            subject="Subject",
            message="x" * 10001,
        )


def test_llm_classification_validates_enums_and_confidence_bounds() -> None:
    classification = LLMClassification(
        category=TicketCategory.TECHNICAL_SUPPORT,
        urgency=TicketUrgency.CRITICAL,
        sentiment=TicketSentiment.FRUSTRATED,
        summary="Enterprise tenant unable to issue invoices.",
        suggested_team="Tier-3 Engineering",
        confidence_score=0.95,
        action_items=["Page on-call engineer"],
    )

    assert classification.category is TicketCategory.TECHNICAL_SUPPORT
    assert classification.urgency is TicketUrgency.CRITICAL
    assert classification.sentiment is TicketSentiment.FRUSTRATED

    with pytest.raises(ValidationError):
        LLMClassification(
            category="INVALID_CATEGORY",
            urgency=TicketUrgency.HIGH,
            sentiment=TicketSentiment.NEUTRAL,
            summary="Summary",
            suggested_team="Support",
            confidence_score=0.5,
        )

    with pytest.raises(ValidationError):
        LLMClassification(
            category=TicketCategory.BILLING,
            urgency="SUPER_URGENT",
            sentiment=TicketSentiment.NEUTRAL,
            summary="Summary",
            suggested_team="Support",
            confidence_score=0.5,
        )

    with pytest.raises(ValidationError):
        LLMClassification(
            category=TicketCategory.BILLING,
            urgency=TicketUrgency.LOW,
            sentiment="CONFUSED",
            summary="Summary",
            suggested_team="Support",
            confidence_score=0.5,
        )

    with pytest.raises(ValidationError):
        LLMClassification(
            category=TicketCategory.BILLING,
            urgency=TicketUrgency.LOW,
            sentiment=TicketSentiment.NEUTRAL,
            summary="Summary",
            suggested_team="Support",
            confidence_score=1.5,
        )

    with pytest.raises(ValidationError):
        LLMClassification(
            category=TicketCategory.BILLING,
            urgency=TicketUrgency.LOW,
            sentiment=TicketSentiment.NEUTRAL,
            summary="Summary",
            suggested_team="Support",
            confidence_score=-0.1,
        )


def test_ticket_response_from_orm_model_and_list_response() -> None:
    ticket_id = uuid4()
    created_at = datetime.now(UTC)
    ticket = Ticket(
        id=ticket_id,
        idempotency_key="evt_schema_test_001",
        status=TicketStatus.CLASSIFIED.value,
        source="support_form",
        sender="ana@cliente.com",
        subject="Erro no SSO",
        message="Equipe travada sem login.",
        ticket_metadata={"company_id": "comp_123", "plan": "enterprise"},
        category=TicketCategory.ACCOUNT_ACCESS.value,
        urgency=TicketUrgency.HIGH.value,
        sentiment=TicketSentiment.FRUSTRATED.value,
        summary="Equipe bloqueada no login via SSO.",
        suggested_team="Identity & Access",
        confidence_score=0.92,
        action_items=["Verificar provedor SAML"],
        llm_model="gemini-2.5-flash",
        llm_latency_ms=420,
        webhook_delivered=True,
        s3_audit_key="audit/2026/11/23/ticket.json",
        created_at=created_at,
    )

    response = TicketResponse.from_orm_model(ticket)

    assert response.id == ticket_id
    assert response.status is TicketStatus.CLASSIFIED
    assert response.metadata == {"company_id": "comp_123", "plan": "enterprise"}
    assert response.classification.category is TicketCategory.ACCOUNT_ACCESS
    assert response.classification.urgency is TicketUrgency.HIGH
    assert response.classification.sentiment is TicketSentiment.FRUSTRATED
    assert response.classification.action_items == ["Verificar provedor SAML"]
    assert response.webhook_delivered is True

    listing = TicketListResponse(items=[response], total=1, limit=20, offset=0)
    assert listing.total == 1
    assert len(listing.items) == 1

    with pytest.raises(ValidationError):
        TicketListResponse(items=[], total=0, limit=0, offset=0)


def test_metrics_response_validates_delivery_rate_bounds() -> None:
    metrics = MetricsResponse(
        total_tickets=10,
        by_urgency={"CRITICAL": 2, "HIGH": 3, "MEDIUM": 5},
        by_category={"TECHNICAL_SUPPORT": 6, "BILLING": 4},
        avg_llm_latency_ms=650.5,
        webhook_delivery_rate=0.8,
    )

    assert metrics.total_tickets == 10
    assert metrics.webhook_delivery_rate == 0.8

    with pytest.raises(ValidationError):
        MetricsResponse(
            total_tickets=1,
            by_urgency={},
            by_category={},
            avg_llm_latency_ms=100.0,
            webhook_delivery_rate=1.2,
        )
