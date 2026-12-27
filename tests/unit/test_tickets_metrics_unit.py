import math
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from hypothesis import given
from hypothesis import strategies as st
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.metrics import (
    ELIGIBLE_ALERT_URGENCIES,
    build_metrics_query,
    build_metrics_response,
    compute_avg_latency_ms,
    compute_webhook_delivery_rate,
)
from app.api.v1.tickets import (
    DEFAULT_TICKETS_LIMIT,
    MAX_TICKETS_LIMIT,
    MAX_TICKETS_OFFSET,
    build_ticket_filters,
    build_tickets_count_query,
    build_tickets_list_query,
)
from app.config import Settings, get_settings
from app.database import get_db
from app.dependencies import get_redis_service
from app.main import app
from app.models.ticket import Ticket
from app.schemas.ticket import (
    TicketCategory,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
)
from app.services.redis_service import RATE_LIMIT_WINDOW_SECONDS, RedisService

VALID_API_KEY = "unit-test-analytics-key"


def _compile_pg_sql(statement: object) -> str:
    return str(statement.compile(dialect=postgresql.dialect()))


def _make_ticket(
    *,
    urgency: TicketUrgency = TicketUrgency.HIGH,
    category: TicketCategory = TicketCategory.TECHNICAL_SUPPORT,
    status: TicketStatus = TicketStatus.CLASSIFIED,
    llm_latency_ms: int = 500,
    webhook_delivered: bool = True,
    s3_audit_key: str | None = "ab12/audit/2026/12/27/t.json",
    created_at: datetime | None = None,
) -> Ticket:
    return Ticket(
        id=uuid.uuid4(),
        idempotency_key=f"evt_{uuid.uuid4().hex}",
        status=status,
        source="support_form",
        sender="ana@empresa.com.br",
        subject="Falha no modulo fiscal",
        message="Nao conseguimos emitir notas fiscais.",
        ticket_metadata={"company_id": "comp_01", "plan": "enterprise"},
        category=category,
        urgency=urgency,
        sentiment=TicketSentiment.FRUSTRATED,
        summary="Cliente bloqueado na emissao fiscal.",
        suggested_team="Tier-3 Engineering",
        confidence_score=0.95,
        action_items=["Verificar logs de NF-e"],
        llm_model="gemini-2.5-flash",
        llm_latency_ms=llm_latency_ms,
        webhook_delivered=webhook_delivered,
        s3_audit_key=s3_audit_key,
        created_at=created_at or datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC),
    )


def _make_metrics_row(
    *,
    urgency_grouping: int,
    category_grouping: int,
    urgency: TicketUrgency | None = None,
    category: TicketCategory | None = None,
    ticket_count: int = 0,
    avg_llm_latency_ms: Decimal | float | int | None = None,
    eligible_alert_tickets: int = 0,
    delivered_alert_tickets: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        urgency_grouping=urgency_grouping,
        category_grouping=category_grouping,
        urgency=urgency,
        category=category,
        ticket_count=ticket_count,
        avg_llm_latency_ms=avg_llm_latency_ms,
        eligible_alert_tickets=eligible_alert_tickets,
        delivered_alert_tickets=delivered_alert_tickets,
    )


def _install_overrides(
    *,
    settings: Settings,
    db_session: AsyncSession,
    redis_service: RedisService,
) -> None:
    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    async def override_get_redis() -> AsyncGenerator[RedisService, None]:
        yield redis_service

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_redis_service] = override_get_redis


def _make_redis_mock(*, allowed: bool = True) -> AsyncMock:
    redis_service = AsyncMock(spec=RedisService)
    redis_service.check_rate_limit = AsyncMock(return_value=allowed)
    return redis_service


def test_build_ticket_filters_handles_none_single_and_combined() -> None:
    assert build_ticket_filters() == []

    urgency_only = build_ticket_filters(urgency=TicketUrgency.CRITICAL)
    assert len(urgency_only) == 1
    assert "tickets.urgency" in _compile_pg_sql(urgency_only[0])

    category_only = build_ticket_filters(category=TicketCategory.BILLING)
    assert len(category_only) == 1
    assert "tickets.category" in _compile_pg_sql(category_only[0])

    status_only = build_ticket_filters(status=TicketStatus.PENDING_MANUAL_TRIAGE)
    assert len(status_only) == 1
    assert "tickets.status" in _compile_pg_sql(status_only[0])

    combined = build_ticket_filters(
        urgency=TicketUrgency.HIGH,
        category=TicketCategory.SALES_LEAD,
        status=TicketStatus.CLASSIFIED,
    )
    assert len(combined) == 3


def test_build_tickets_queries_compile_expected_clauses() -> None:
    filters = build_ticket_filters(
        urgency=TicketUrgency.HIGH,
        category=TicketCategory.TECHNICAL_SUPPORT,
    )

    count_sql = _compile_pg_sql(build_tickets_count_query(filters))
    assert "SELECT count(tickets.id)" in count_sql
    assert "WHERE tickets.urgency =" in count_sql
    assert "tickets.category =" in count_sql

    list_sql = _compile_pg_sql(build_tickets_list_query(filters, limit=15, offset=5))
    assert "count(tickets.id) OVER () AS total_count" in list_sql
    assert "WHERE tickets.urgency =" in list_sql
    assert "ORDER BY tickets.created_at DESC, tickets.id DESC" in list_sql
    assert "LIMIT" in list_sql
    assert "OFFSET" in list_sql

    unfiltered_count_sql = _compile_pg_sql(build_tickets_count_query([]))
    assert "WHERE" not in unfiltered_count_sql


def test_build_metrics_query_compiles_single_snapshot_grouping_sets() -> None:
    assert set(ELIGIBLE_ALERT_URGENCIES) == {TicketUrgency.HIGH, TicketUrgency.CRITICAL}

    metrics_sql = _compile_pg_sql(build_metrics_query())
    assert "grouping(tickets.urgency) AS urgency_grouping" in metrics_sql
    assert "grouping(tickets.category) AS category_grouping" in metrics_sql
    assert "GROUP BY GROUPING SETS((), (tickets.urgency), (tickets.category))" in metrics_sql
    assert "FILTER (WHERE tickets.urgency IN" in metrics_sql
    assert "tickets.webhook_delivered IS true" in metrics_sql
    assert "AS ticket_count" in metrics_sql
    assert "AS avg_llm_latency_ms" in metrics_sql
    assert "AS eligible_alert_tickets" in metrics_sql
    assert "AS delivered_alert_tickets" in metrics_sql


@pytest.mark.parametrize(
    ("raw_avg", "expected"),
    [
        (None, 0.0),
        (0, 0.0),
        (Decimal("795.4000"), 795.4),
        (Decimal("123.4567"), 123.46),
        (100 / 3, 33.33),
        (-5.0, 0.0),
    ],
)
def test_compute_avg_latency_ms(raw_avg: Decimal | float | int | None, expected: float) -> None:
    assert compute_avg_latency_ms(raw_avg) == expected


@pytest.mark.parametrize(
    ("delivered", "eligible", "expected"),
    [
        (0, 0, 0.0),
        (2, 0, 0.0),
        (0, 3, 0.0),
        (3, 4, 0.75),
        (2, 3, 0.6667),
        (5, 5, 1.0),
        (6, 5, 1.0),
        (-1, 5, 0.0),
    ],
)
def test_compute_webhook_delivery_rate(delivered: int, eligible: int, expected: float) -> None:
    assert compute_webhook_delivery_rate(delivered, eligible) == expected


def test_build_metrics_response_handles_empty_zero_and_populated_rows() -> None:
    empty_response = build_metrics_response([])
    assert empty_response.model_dump() == {
        "total_tickets": 0,
        "by_urgency": {},
        "by_category": {},
        "avg_llm_latency_ms": 0.0,
        "webhook_delivery_rate": 0.0,
    }

    zero_summary = build_metrics_response(
        [_make_metrics_row(urgency_grouping=1, category_grouping=1)]
    )
    assert zero_summary.model_dump() == {
        "total_tickets": 0,
        "by_urgency": {},
        "by_category": {},
        "avg_llm_latency_ms": 0.0,
        "webhook_delivery_rate": 0.0,
    }

    populated = build_metrics_response(
        [
            _make_metrics_row(
                urgency_grouping=1,
                category_grouping=1,
                ticket_count=6,
                avg_llm_latency_ms=Decimal("612.345"),
                eligible_alert_tickets=4,
                delivered_alert_tickets=3,
            ),
            _make_metrics_row(
                urgency_grouping=0,
                category_grouping=1,
                urgency=TicketUrgency.CRITICAL,
                ticket_count=2,
            ),
            _make_metrics_row(
                urgency_grouping=0,
                category_grouping=1,
                urgency=TicketUrgency.HIGH,
                ticket_count=2,
            ),
            _make_metrics_row(
                urgency_grouping=0,
                category_grouping=1,
                urgency=TicketUrgency.LOW,
                ticket_count=2,
            ),
            _make_metrics_row(
                urgency_grouping=1,
                category_grouping=0,
                category=TicketCategory.TECHNICAL_SUPPORT,
                ticket_count=4,
            ),
            _make_metrics_row(
                urgency_grouping=1,
                category_grouping=0,
                category=TicketCategory.BILLING,
                ticket_count=2,
            ),
        ]
    )
    assert populated.model_dump() == {
        "total_tickets": 6,
        "by_urgency": {"CRITICAL": 2, "HIGH": 2, "LOW": 2},
        "by_category": {"TECHNICAL_SUPPORT": 4, "BILLING": 2},
        "avg_llm_latency_ms": 612.35,
        "webhook_delivery_rate": 0.75,
    }


@given(
    delivered=st.integers(min_value=-10, max_value=1000),
    eligible=st.integers(min_value=-10, max_value=1000),
)
def test_compute_webhook_delivery_rate_property(delivered: int, eligible: int) -> None:
    rate = compute_webhook_delivery_rate(delivered, eligible)
    assert 0.0 <= rate <= 1.0
    if eligible <= 0 or delivered <= 0:
        assert rate == 0.0
    elif delivered >= eligible:
        assert rate == 1.0


@given(
    raw_avg=st.one_of(
        st.none(),
        st.integers(min_value=-1000, max_value=1_000_000),
        st.floats(
            min_value=-1000.0,
            max_value=1_000_000.0,
            allow_nan=False,
            allow_infinity=False,
        ),
    )
)
def test_compute_avg_latency_ms_property(raw_avg: float | int | None) -> None:
    value = compute_avg_latency_ms(raw_avg)
    assert value >= 0.0
    assert math.isfinite(value)


async def test_list_tickets_endpoint_returns_paginated_payload_in_single_query(
    async_client: AsyncClient,
) -> None:
    ticket = _make_ticket(
        urgency=TicketUrgency.CRITICAL,
        category=TicketCategory.TECHNICAL_SUPPORT,
        status=TicketStatus.CLASSIFIED,
    )
    list_result = MagicMock()
    list_result.all = MagicMock(return_value=[(ticket, 12)])

    db_session = AsyncMock(spec=AsyncSession)
    db_session.execute = AsyncMock(return_value=list_result)
    redis_service = _make_redis_mock()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        response = await async_client.get(
            "/api/v1/tickets",
            headers={"X-API-Key": VALID_API_KEY},
            params={
                "urgency": "CRITICAL",
                "category": "TECHNICAL_SUPPORT",
                "status": "CLASSIFIED",
                "limit": 10,
                "offset": 0,
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 12
    assert body["limit"] == 10
    assert body["offset"] == 0
    assert len(body["items"]) == 1
    assert body["items"][0]["id"] == str(ticket.id)
    assert body["items"][0]["classification"]["urgency"] == "CRITICAL"
    assert db_session.execute.await_count == 1


async def test_list_tickets_endpoint_empty_first_page_uses_single_query(
    async_client: AsyncClient,
) -> None:
    list_result = MagicMock()
    list_result.all = MagicMock(return_value=[])

    db_session = AsyncMock(spec=AsyncSession)
    db_session.execute = AsyncMock(return_value=list_result)
    redis_service = _make_redis_mock()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        response = await async_client.get(
            "/api/v1/tickets",
            headers={"X-API-Key": VALID_API_KEY},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "total": 0,
        "limit": DEFAULT_TICKETS_LIMIT,
        "offset": 0,
    }
    assert db_session.execute.await_count == 1


async def test_list_tickets_endpoint_empty_past_end_page_queries_fallback_count(
    async_client: AsyncClient,
) -> None:
    list_result = MagicMock()
    list_result.all = MagicMock(return_value=[])
    count_result = MagicMock()
    count_result.scalar_one = MagicMock(return_value=6)

    db_session = AsyncMock(spec=AsyncSession)
    db_session.execute = AsyncMock(side_effect=[list_result, count_result])
    redis_service = _make_redis_mock()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        response = await async_client.get(
            "/api/v1/tickets",
            headers={"X-API-Key": VALID_API_KEY},
            params={"limit": 10, "offset": 20},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "items": [],
        "total": 6,
        "limit": 10,
        "offset": 20,
    }
    assert db_session.execute.await_count == 2


@pytest.mark.parametrize(
    "params",
    [
        {"urgency": "INVALID"},
        {"category": "INVALID"},
        {"status": "INVALID"},
        {"limit": 0},
        {"limit": MAX_TICKETS_LIMIT + 1},
        {"offset": -1},
        {"offset": MAX_TICKETS_OFFSET + 1},
        {"offset": 2**63},
    ],
)
async def test_list_tickets_endpoint_rejects_invalid_query_params(
    async_client: AsyncClient,
    params: dict[str, object],
) -> None:
    db_session = AsyncMock(spec=AsyncSession)
    redis_service = _make_redis_mock()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        response = await async_client.get(
            "/api/v1/tickets",
            headers={"X-API-Key": VALID_API_KEY},
            params=params,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422
    db_session.execute.assert_not_awaited()


async def test_get_metrics_endpoint_returns_aggregated_payload_in_single_query(
    async_client: AsyncClient,
) -> None:
    metrics_result = MagicMock()
    metrics_result.all = MagicMock(
        return_value=[
            _make_metrics_row(
                urgency_grouping=1,
                category_grouping=1,
                ticket_count=6,
                avg_llm_latency_ms=Decimal("612.345"),
                eligible_alert_tickets=4,
                delivered_alert_tickets=3,
            ),
            _make_metrics_row(
                urgency_grouping=0,
                category_grouping=1,
                urgency=TicketUrgency.CRITICAL,
                ticket_count=2,
            ),
            _make_metrics_row(
                urgency_grouping=0,
                category_grouping=1,
                urgency=TicketUrgency.HIGH,
                ticket_count=2,
            ),
            _make_metrics_row(
                urgency_grouping=0,
                category_grouping=1,
                urgency=TicketUrgency.LOW,
                ticket_count=2,
            ),
            _make_metrics_row(
                urgency_grouping=1,
                category_grouping=0,
                category=TicketCategory.TECHNICAL_SUPPORT,
                ticket_count=4,
            ),
            _make_metrics_row(
                urgency_grouping=1,
                category_grouping=0,
                category=TicketCategory.BILLING,
                ticket_count=2,
            ),
        ]
    )

    db_session = AsyncMock(spec=AsyncSession)
    db_session.execute = AsyncMock(return_value=metrics_result)
    redis_service = _make_redis_mock()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        response = await async_client.get(
            "/api/v1/metrics",
            headers={"X-API-Key": VALID_API_KEY},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "total_tickets": 6,
        "by_urgency": {"CRITICAL": 2, "HIGH": 2, "LOW": 2},
        "by_category": {"TECHNICAL_SUPPORT": 4, "BILLING": 2},
        "avg_llm_latency_ms": 612.35,
        "webhook_delivery_rate": 0.75,
    }
    assert db_session.execute.await_count == 1


async def test_get_metrics_endpoint_handles_empty_database(
    async_client: AsyncClient,
) -> None:
    metrics_result = MagicMock()
    metrics_result.all = MagicMock(
        return_value=[_make_metrics_row(urgency_grouping=1, category_grouping=1)]
    )

    db_session = AsyncMock(spec=AsyncSession)
    db_session.execute = AsyncMock(return_value=metrics_result)
    redis_service = _make_redis_mock()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        response = await async_client.get(
            "/api/v1/metrics",
            headers={"X-API-Key": VALID_API_KEY},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "total_tickets": 0,
        "by_urgency": {},
        "by_category": {},
        "avg_llm_latency_ms": 0.0,
        "webhook_delivery_rate": 0.0,
    }
    assert db_session.execute.await_count == 1


@pytest.mark.parametrize("path", ["/api/v1/tickets", "/api/v1/metrics"])
async def test_analytics_endpoints_enforce_auth_and_rate_limit(
    async_client: AsyncClient,
    path: str,
) -> None:
    db_session = AsyncMock(spec=AsyncSession)
    redis_service = _make_redis_mock(allowed=False)
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)

    _install_overrides(settings=settings, db_session=db_session, redis_service=redis_service)
    try:
        missing_key = await async_client.get(path)
        wrong_key = await async_client.get(path, headers={"X-API-Key": "invalid-key"})
        throttled = await async_client.get(path, headers={"X-API-Key": VALID_API_KEY})
    finally:
        app.dependency_overrides.clear()

    assert missing_key.status_code == 401
    assert wrong_key.status_code == 401
    assert throttled.status_code == 429
    assert throttled.headers["retry-after"] == str(RATE_LIMIT_WINDOW_SECONDS)
    db_session.execute.assert_not_awaited()
