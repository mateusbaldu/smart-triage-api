import os
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from httpx import AsyncClient
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import create_db_engine, get_db
from app.main import app
from app.models.ticket import Ticket
from app.schemas.ticket import (
    TicketCategory,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
)
from app.services.redis_service import (
    RATE_LIMIT_WINDOW_SECONDS,
    RedisService,
    redis_client_context,
)


def _build_integration_settings(*, rate_limit_per_minute: int = 30) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        db_use_null_pool=True,
        api_key=f"it-analytics-{uuid.uuid4().hex}",
        rate_limit_per_minute=rate_limit_per_minute,
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+asyncpg://postgres:postgres@localhost:5433/smart_triage",
        ),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    )


def _make_ticket(
    *,
    ticket_id: uuid.UUID,
    urgency: TicketUrgency,
    category: TicketCategory,
    status: TicketStatus,
    llm_latency_ms: int,
    webhook_delivered: bool,
    created_at: datetime,
    sentiment: TicketSentiment = TicketSentiment.NEUTRAL,
) -> Ticket:
    return Ticket(
        id=ticket_id,
        idempotency_key=f"evt_it_analytics_{uuid.uuid4().hex}",
        status=status,
        source="support_form",
        sender="cliente@empresa.com.br",
        subject=f"Chamado {category} {urgency}",
        message="Mensagem de teste de integracao para analytics.",
        ticket_metadata={"company_id": "comp_it", "plan": "enterprise"},
        category=category,
        urgency=urgency,
        sentiment=sentiment,
        summary="Resumo sintetico de teste.",
        suggested_team="Support",
        confidence_score=0.9,
        action_items=["Revisar chamado"],
        llm_model="mock",
        llm_latency_ms=llm_latency_ms,
        webhook_delivered=webhook_delivered,
        s3_audit_key=None,
        created_at=created_at,
    )


@asynccontextmanager
async def _isolated_analytics_env(
    *,
    rate_limit_per_minute: int = 30,
) -> AsyncGenerator[tuple[Settings, AsyncSession], None]:
    settings = _build_integration_settings(rate_limit_per_minute=rate_limit_per_minute)
    engine = create_db_engine(settings)
    connection = await engine.connect()
    transaction = await connection.begin()
    session = AsyncSession(bind=connection, expire_on_commit=False)

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield session

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_get_db

    try:
        await session.execute(delete(Ticket))
        await session.flush()
        yield settings, session
    finally:
        app.dependency_overrides.clear()
        await session.close()
        await transaction.rollback()
        await connection.close()
        await engine.dispose()

        async with redis_client_context(settings.redis_url) as client:
            hashed_prefix = RedisService._hash_api_key(settings.api_key)
            rate_keys = await client.keys(f"rate:{hashed_prefix}:*")
            if rate_keys:
                await client.delete(*rate_keys)


async def test_tickets_and_metrics_return_empty_state(
    async_client: AsyncClient,
) -> None:
    async with _isolated_analytics_env() as (settings, _session):
        headers = {"X-API-Key": settings.api_key}
        tickets_resp = await async_client.get("/api/v1/tickets", headers=headers)
        metrics_resp = await async_client.get("/api/v1/metrics", headers=headers)

    assert tickets_resp.status_code == 200
    assert tickets_resp.json() == {"items": [], "total": 0, "limit": 20, "offset": 0}

    assert metrics_resp.status_code == 200
    assert metrics_resp.json() == {
        "total_tickets": 0,
        "by_urgency": {},
        "by_category": {},
        "avg_llm_latency_ms": 0.0,
        "webhook_delivery_rate": 0.0,
    }


async def test_tickets_pagination_filters_and_metrics_accuracy(
    async_client: AsyncClient,
) -> None:
    tie_ts = datetime(2026, 12, 27, 14, 0, 0, tzinfo=UTC)
    id_low_tie = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_high_tie = uuid.UUID("00000000-0000-0000-0000-000000000002")

    seeded = [
        _make_ticket(
            ticket_id=uuid.UUID("00000000-0000-0000-0000-000000000010"),
            urgency=TicketUrgency.CRITICAL,
            category=TicketCategory.TECHNICAL_SUPPORT,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=100,
            webhook_delivered=True,
            created_at=datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC),
            sentiment=TicketSentiment.ANGRY,
        ),
        _make_ticket(
            ticket_id=id_high_tie,
            urgency=TicketUrgency.CRITICAL,
            category=TicketCategory.TECHNICAL_SUPPORT,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=200,
            webhook_delivered=True,
            created_at=tie_ts,
            sentiment=TicketSentiment.FRUSTRATED,
        ),
        _make_ticket(
            ticket_id=id_low_tie,
            urgency=TicketUrgency.HIGH,
            category=TicketCategory.BILLING,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=300,
            webhook_delivered=True,
            created_at=tie_ts,
        ),
        _make_ticket(
            ticket_id=uuid.UUID("00000000-0000-0000-0000-000000000004"),
            urgency=TicketUrgency.HIGH,
            category=TicketCategory.OTHER,
            status=TicketStatus.PENDING_MANUAL_TRIAGE,
            llm_latency_ms=400,
            webhook_delivered=False,
            created_at=datetime(2026, 12, 27, 13, 0, 0, tzinfo=UTC),
        ),
        _make_ticket(
            ticket_id=uuid.UUID("00000000-0000-0000-0000-000000000005"),
            urgency=TicketUrgency.MEDIUM,
            category=TicketCategory.BILLING,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=500,
            webhook_delivered=True,
            created_at=datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC),
        ),
        _make_ticket(
            ticket_id=uuid.UUID("00000000-0000-0000-0000-000000000006"),
            urgency=TicketUrgency.LOW,
            category=TicketCategory.SALES_LEAD,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=600,
            webhook_delivered=False,
            created_at=datetime(2026, 12, 27, 11, 0, 0, tzinfo=UTC),
            sentiment=TicketSentiment.POSITIVE,
        ),
    ]

    expected_order = [
        "00000000-0000-0000-0000-000000000010",
        str(id_high_tie),
        str(id_low_tie),
        "00000000-0000-0000-0000-000000000004",
        "00000000-0000-0000-0000-000000000005",
        "00000000-0000-0000-0000-000000000006",
    ]

    async with _isolated_analytics_env() as (settings, session):
        session.add_all(seeded)
        await session.flush()
        headers = {"X-API-Key": settings.api_key}

        page_1 = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"limit": 2, "offset": 0},
        )
        page_2 = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"limit": 2, "offset": 2},
        )
        page_3 = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"limit": 2, "offset": 4},
        )
        past_end = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"limit": 2, "offset": 10},
        )

        by_urgency = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"urgency": "HIGH"},
        )
        by_category = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"category": "BILLING"},
        )
        by_status = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={"status": "PENDING_MANUAL_TRIAGE"},
        )
        combined = await async_client.get(
            "/api/v1/tickets",
            headers=headers,
            params={
                "urgency": "HIGH",
                "category": "OTHER",
                "status": "PENDING_MANUAL_TRIAGE",
            },
        )
        metrics_resp = await async_client.get("/api/v1/metrics", headers=headers)

    assert [p.status_code for p in (page_1, page_2, page_3, past_end)] == [200, 200, 200, 200]
    collected_ids = [
        item["id"] for page in (page_1, page_2, page_3) for item in page.json()["items"]
    ]
    assert collected_ids == expected_order
    assert len(set(collected_ids)) == 6
    assert page_1.json()["total"] == 6
    assert page_2.json()["total"] == 6
    assert page_3.json()["total"] == 6
    assert past_end.json() == {"items": [], "total": 6, "limit": 2, "offset": 10}

    assert by_urgency.status_code == 200
    assert by_urgency.json()["total"] == 2
    assert all(item["classification"]["urgency"] == "HIGH" for item in by_urgency.json()["items"])

    assert by_category.status_code == 200
    assert by_category.json()["total"] == 2
    assert all(
        item["classification"]["category"] == "BILLING" for item in by_category.json()["items"]
    )

    assert by_status.status_code == 200
    assert by_status.json()["total"] == 1
    assert by_status.json()["items"][0]["status"] == "PENDING_MANUAL_TRIAGE"

    assert combined.status_code == 200
    assert combined.json()["total"] == 1
    assert combined.json()["items"][0]["id"] == "00000000-0000-0000-0000-000000000004"

    assert metrics_resp.status_code == 200
    assert metrics_resp.json() == {
        "total_tickets": 6,
        "by_urgency": {"CRITICAL": 2, "HIGH": 2, "MEDIUM": 1, "LOW": 1},
        "by_category": {
            "TECHNICAL_SUPPORT": 2,
            "BILLING": 2,
            "OTHER": 1,
            "SALES_LEAD": 1,
        },
        "avg_llm_latency_ms": 350.0,
        "webhook_delivery_rate": 0.75,
    }


async def test_metrics_returns_zero_delivery_rate_when_no_eligible_tickets(
    async_client: AsyncClient,
) -> None:
    seeded = [
        _make_ticket(
            ticket_id=uuid.uuid4(),
            urgency=TicketUrgency.MEDIUM,
            category=TicketCategory.BILLING,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=250,
            webhook_delivered=True,
            created_at=datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC),
        ),
        _make_ticket(
            ticket_id=uuid.uuid4(),
            urgency=TicketUrgency.LOW,
            category=TicketCategory.FEATURE_REQUEST,
            status=TicketStatus.CLASSIFIED,
            llm_latency_ms=150,
            webhook_delivered=False,
            created_at=datetime(2026, 12, 27, 11, 0, 0, tzinfo=UTC),
        ),
    ]

    async with _isolated_analytics_env() as (settings, session):
        session.add_all(seeded)
        await session.flush()
        metrics_resp = await async_client.get(
            "/api/v1/metrics",
            headers={"X-API-Key": settings.api_key},
        )

    assert metrics_resp.status_code == 200
    assert metrics_resp.json() == {
        "total_tickets": 2,
        "by_urgency": {"MEDIUM": 1, "LOW": 1},
        "by_category": {"BILLING": 1, "FEATURE_REQUEST": 1},
        "avg_llm_latency_ms": 200.0,
        "webhook_delivery_rate": 0.0,
    }


async def test_analytics_endpoints_enforce_real_auth_and_rate_limit(
    async_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.services.redis_service.time",
        SimpleNamespace(time=lambda: 1_700_000_000.0),
    )
    async with _isolated_analytics_env(rate_limit_per_minute=2) as (settings, _session):
        headers = {"X-API-Key": settings.api_key}

        missing_tickets = await async_client.get("/api/v1/tickets")
        wrong_metrics = await async_client.get(
            "/api/v1/metrics",
            headers={"X-API-Key": "wrong-key"},
        )
        first = await async_client.get("/api/v1/tickets", headers=headers)
        second = await async_client.get("/api/v1/metrics", headers=headers)
        third_tickets = await async_client.get("/api/v1/tickets", headers=headers)
        fourth_metrics = await async_client.get("/api/v1/metrics", headers=headers)

    assert missing_tickets.status_code == 401
    assert wrong_metrics.status_code == 401
    assert first.status_code == 200
    assert second.status_code == 200
    assert third_tickets.status_code == 429
    assert third_tickets.headers["retry-after"] == str(RATE_LIMIT_WINDOW_SECONDS)
    assert fourth_metrics.status_code == 429
    assert fourth_metrics.headers["retry-after"] == str(RATE_LIMIT_WINDOW_SECONDS)
