from uuid import uuid4

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.database import create_db_engine
from app.models.ticket import Ticket
from app.schemas.ticket import (
    TicketCategory,
    TicketResponse,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
)


def build_ticket(idempotency_key: str) -> Ticket:
    return Ticket(
        idempotency_key=idempotency_key,
        status=TicketStatus.CLASSIFIED,
        source="support_form",
        sender="carlos.silva@empresa.com",
        subject="Sistema de faturamento fora do ar",
        message="Nao conseguimos emitir notas fiscais desde as 09h.",
        ticket_metadata={"company_id": "comp_98765", "plan": "enterprise"},
        category=TicketCategory.TECHNICAL_SUPPORT,
        urgency=TicketUrgency.CRITICAL,
        sentiment=TicketSentiment.FRUSTRATED,
        summary="Cliente Enterprise sem emissao de NF-e.",
        suggested_team="Tier-3 Engineering",
        confidence_score=0.97,
        action_items=["Acionar plantao", "Checar logs de NF-e"],
        llm_model="gemini-2.5-flash",
        llm_latency_ms=842,
        webhook_delivered=False,
        s3_audit_key=None,
    )


@pytest.mark.asyncio
async def test_ticket_insert_select_and_unique_idempotency_key() -> None:
    engine = create_db_engine(Settings(db_use_null_pool=True))
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    key = f"evt_db_test_{uuid4()}"

    try:
        async with session_factory() as session:
            ticket = build_ticket(idempotency_key=key)
            session.add(ticket)
            await session.commit()

            result = await session.execute(select(Ticket).where(Ticket.idempotency_key == key))
            stored = result.scalar_one()

            assert stored.id is not None
            assert stored.created_at is not None
            assert stored.status is TicketStatus.CLASSIFIED
            assert stored.category is TicketCategory.TECHNICAL_SUPPORT
            assert stored.urgency is TicketUrgency.CRITICAL
            assert stored.sentiment is TicketSentiment.FRUSTRATED
            assert stored.ticket_metadata == {"company_id": "comp_98765", "plan": "enterprise"}
            assert stored.action_items == ["Acionar plantao", "Checar logs de NF-e"]
            assert stored.webhook_delivered is False
            assert stored.s3_audit_key is None

            response = TicketResponse.from_orm_model(stored)
            assert response.idempotency_key == key
            assert response.classification.urgency is TicketUrgency.CRITICAL

        async with session_factory() as session:
            duplicate = build_ticket(idempotency_key=key)
            session.add(duplicate)
            with pytest.raises(IntegrityError):
                await session.commit()
            await session.rollback()
    finally:
        async with session_factory() as session:
            await session.execute(delete(Ticket).where(Ticket.idempotency_key == key))
            await session.commit()
        await engine.dispose()
