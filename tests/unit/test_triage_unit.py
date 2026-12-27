import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.triage import IDEMPOTENCY_HIT_HEADER, LLM_UNAVAILABLE_RETRY_AFTER_SECONDS
from app.config import Settings, get_settings
from app.database import get_db
from app.dependencies import (
    get_alert_provider_factory,
    get_llm_provider_factory,
    get_redis_service,
    get_s3_audit_service_factory,
)
from app.main import app
from app.models.ticket import Ticket
from app.schemas.ticket import (
    LLMClassification,
    TicketCategory,
    TicketResponse,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
)
from app.services.llm_service import (
    BaseLLMProvider,
    LLMResult,
    LLMServiceError,
    build_manual_triage_classification,
)
from app.services.redis_service import (
    RATE_LIMIT_WINDOW_SECONDS,
    IdempotencyClaim,
    IdempotencyStatus,
    RedisService,
)
from app.services.s3_service import S3AuditService
from app.services.webhook_service import BaseAlertProvider

VALID_API_KEY = "unit-test-api-key"
DEFAULT_IDEMPOTENCY_KEY = "evt_unit_20261227_001"
SAMPLE_REQUEST_BODY: dict[str, Any] = {
    "source": "support_form",
    "sender": "carlos.silva@empresa.com.br",
    "subject": "Sistema de faturamento fora do ar",
    "message": "Desde as 09h nao conseguimos emitir notas fiscais.",
    "metadata": {"company_id": "comp_98765", "plan": "enterprise"},
}


def _make_classification(urgency: TicketUrgency = TicketUrgency.CRITICAL) -> LLMClassification:
    return LLMClassification(
        category=TicketCategory.TECHNICAL_SUPPORT,
        urgency=urgency,
        sentiment=TicketSentiment.FRUSTRATED,
        summary="Cliente Enterprise sem emissao de NF-e.",
        suggested_team="Tier-3 Engineering / On-Call",
        confidence_score=0.97,
        action_items=["Acionar engenheiro de plantao"],
    )


def _make_persisted_ticket(
    *,
    ticket_id: uuid.UUID | None = None,
    idempotency_key: str = DEFAULT_IDEMPOTENCY_KEY,
    status: TicketStatus = TicketStatus.CLASSIFIED,
    urgency: TicketUrgency = TicketUrgency.CRITICAL,
    llm_model: str = "gemini-2.5-flash",
    llm_latency_ms: int = 842,
    s3_audit_key: str | None = "ab12/audit/2026/12/27/test.json",
    webhook_delivered: bool = True,
) -> Ticket:
    classification = _make_classification(urgency=urgency)
    return Ticket(
        id=ticket_id or uuid.uuid4(),
        idempotency_key=idempotency_key,
        status=status,
        source=SAMPLE_REQUEST_BODY["source"],
        sender=SAMPLE_REQUEST_BODY["sender"],
        subject=SAMPLE_REQUEST_BODY["subject"],
        message=SAMPLE_REQUEST_BODY["message"],
        ticket_metadata=SAMPLE_REQUEST_BODY["metadata"],
        category=classification.category,
        urgency=classification.urgency,
        sentiment=classification.sentiment,
        summary=classification.summary,
        suggested_team=classification.suggested_team,
        confidence_score=classification.confidence_score,
        action_items=classification.action_items,
        llm_model=llm_model,
        llm_latency_ms=llm_latency_ms,
        webhook_delivered=webhook_delivered,
        s3_audit_key=s3_audit_key,
        created_at=datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC),
    )


def _make_fake_redis_service(
    claim_status: IdempotencyStatus = IdempotencyStatus.ACQUIRED,
    *,
    cached_payload: str | None = None,
    rate_limit_allowed: bool = True,
) -> tuple[AsyncMock, IdempotencyClaim]:
    redis_service = AsyncMock(spec=RedisService)
    redis_service.check_rate_limit = AsyncMock(return_value=rate_limit_allowed)
    redis_service.save_idempotency_result = AsyncMock()
    redis_service.release_idempotency_lock = AsyncMock()

    claim = IdempotencyClaim(
        key=DEFAULT_IDEMPOTENCY_KEY,
        status=claim_status,
        cached_payload=cached_payload,
        _service=redis_service,
    )

    @asynccontextmanager
    async def fake_claim_context(_key: str) -> AsyncGenerator[IdempotencyClaim, None]:
        try:
            yield claim
        finally:
            await claim.release_if_pending()

    redis_service.claim_idempotency = MagicMock(side_effect=fake_claim_context)
    return redis_service, claim


def _make_mock_db_session() -> AsyncMock:
    db_session = AsyncMock(spec=AsyncSession)
    db_session.add = MagicMock()
    db_session.flush = AsyncMock()
    db_session.commit = AsyncMock()
    db_session.rollback = AsyncMock()

    async def fake_refresh(instance: Ticket) -> None:
        if instance.id is None:
            instance.id = uuid.uuid4()
        if instance.created_at is None:
            instance.created_at = datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC)

    db_session.refresh = AsyncMock(side_effect=fake_refresh)
    return db_session


def _install_overrides(
    *,
    settings: Settings,
    db_session: AsyncSession,
    redis_service: RedisService,
    llm_factory: MagicMock,
    s3_factory: MagicMock,
    alert_factory: MagicMock,
) -> None:
    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    async def override_get_redis() -> AsyncGenerator[RedisService, None]:
        yield redis_service

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_redis_service] = override_get_redis
    app.dependency_overrides[get_llm_provider_factory] = lambda: llm_factory
    app.dependency_overrides[get_s3_audit_service_factory] = lambda: s3_factory
    app.dependency_overrides[get_alert_provider_factory] = lambda: alert_factory


async def test_triage_returns_201_for_critical_ticket_with_audit_and_alert(
    async_client: AsyncClient,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY, llm_provider="mock")
    db_session = _make_mock_db_session()
    redis_service, claim = _make_fake_redis_service()
    classification = _make_classification(TicketUrgency.CRITICAL)

    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(
        return_value=LLMResult(
            classification=classification,
            llm_model="gemini-2.5-flash",
            latency_ms=420,
        )
    )
    s3_service = AsyncMock(spec=S3AuditService)
    expected_s3_key = "ab12/audit/2026/12/27/ticket.json"
    s3_service.upload_audit_payload = AsyncMock(return_value=expected_s3_key)
    alert_provider = AsyncMock(spec=BaseAlertProvider)
    alert_provider.send_alert = AsyncMock(return_value=True)

    llm_factory = MagicMock(return_value=llm_provider)
    s3_factory = MagicMock(return_value=s3_service)
    alert_factory = MagicMock(return_value=alert_provider)

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    assert IDEMPOTENCY_HIT_HEADER not in response.headers
    body = response.json()
    assert body["idempotency_key"] == DEFAULT_IDEMPOTENCY_KEY
    assert body["status"] == "CLASSIFIED"
    assert body["classification"]["urgency"] == "CRITICAL"
    assert body["llm_model"] == "gemini-2.5-flash"
    assert body["llm_latency_ms"] == 420
    assert body["s3_audit_key"] == expected_s3_key
    assert body["webhook_delivered"] is True

    db_session.add.assert_called_once()
    db_session.flush.assert_awaited_once()
    assert db_session.commit.await_count == 2
    db_session.refresh.assert_awaited_once()

    audit_call = s3_service.upload_audit_payload.await_args
    assert audit_call is not None
    audit_payload = audit_call.args[1]
    assert audit_payload["ticket_id"] == body["id"]
    assert audit_payload["classification"]["urgency"] == "CRITICAL"
    assert audit_payload["metadata"] == SAMPLE_REQUEST_BODY["metadata"]
    assert audit_payload["created_at"] == "2026-12-27T15:00:00+00:00"

    alert_provider.send_alert.assert_awaited_once()
    alert_arg = alert_provider.send_alert.await_args.args[0]
    assert str(alert_arg.ticket_id) == body["id"]
    assert alert_arg.classification.urgency is TicketUrgency.CRITICAL

    assert claim.is_completed is True
    redis_service.save_idempotency_result.assert_awaited_once_with(
        DEFAULT_IDEMPOTENCY_KEY,
        TicketResponse.model_validate(body).model_dump_json(),
    )


@pytest.mark.parametrize("urgency", [TicketUrgency.LOW, TicketUrgency.MEDIUM])
async def test_triage_skips_alert_for_low_and_medium_urgency(
    async_client: AsyncClient,
    urgency: TicketUrgency,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY, llm_provider="mock")
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service()

    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(
        return_value=LLMResult(
            classification=_make_classification(urgency),
            llm_model="mock",
            latency_ms=1,
        )
    )
    s3_service = AsyncMock(spec=S3AuditService)
    s3_service.upload_audit_payload = AsyncMock(return_value="cd34/audit/2026/12/27/t.json")

    llm_factory = MagicMock(return_value=llm_provider)
    s3_factory = MagicMock(return_value=s3_service)
    alert_factory = MagicMock()

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    assert response.json()["webhook_delivered"] is False
    assert response.json()["s3_audit_key"] == "cd34/audit/2026/12/27/t.json"
    alert_factory.assert_not_called()


async def test_triage_returns_200_from_idempotency_cache_without_side_effects(
    async_client: AsyncClient,
) -> None:
    cached_ticket = TicketResponse.from_orm_model(_make_persisted_ticket())
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service(
        IdempotencyStatus.CACHED,
        cached_payload=cached_ticket.model_dump_json(),
    )
    llm_factory = MagicMock()
    s3_factory = MagicMock()
    alert_factory = MagicMock()

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers[IDEMPOTENCY_HIT_HEADER] == "true"
    assert response.json()["id"] == str(cached_ticket.id)
    llm_factory.assert_not_called()
    s3_factory.assert_not_called()
    alert_factory.assert_not_called()
    db_session.add.assert_not_called()


async def test_triage_returns_409_when_idempotency_key_in_progress(
    async_client: AsyncClient,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service(IdempotencyStatus.IN_PROGRESS)
    llm_factory = MagicMock()
    s3_factory = MagicMock()
    alert_factory = MagicMock()

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 409
    llm_factory.assert_not_called()
    s3_factory.assert_not_called()
    alert_factory.assert_not_called()
    db_session.add.assert_not_called()


async def test_triage_llm_failure_in_error_mode_returns_503_and_releases_lock(
    async_client: AsyncClient,
) -> None:
    settings = Settings(
        _env_file=None,
        api_key=VALID_API_KEY,
        llm_fallback_mode="error",
    )
    db_session = _make_mock_db_session()
    redis_service, claim = _make_fake_redis_service()
    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(side_effect=LLMServiceError("provider timeout"))

    llm_factory = MagicMock(return_value=llm_provider)
    s3_factory = MagicMock()
    alert_factory = MagicMock()

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.headers["retry-after"] == LLM_UNAVAILABLE_RETRY_AFTER_SECONDS
    assert claim.is_completed is True
    redis_service.release_idempotency_lock.assert_awaited_once_with(DEFAULT_IDEMPOTENCY_KEY)
    redis_service.save_idempotency_result.assert_not_awaited()
    db_session.add.assert_not_called()
    s3_factory.assert_not_called()
    alert_factory.assert_not_called()


async def test_triage_llm_factory_error_caught_by_error_fallback(
    async_client: AsyncClient,
) -> None:
    settings = Settings(
        _env_file=None,
        api_key=VALID_API_KEY,
        llm_fallback_mode="error",
    )
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service()
    llm_factory = MagicMock(side_effect=LLMServiceError("missing LLM_API_KEY"))
    s3_factory = MagicMock()
    alert_factory = MagicMock()

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.headers["retry-after"] == LLM_UNAVAILABLE_RETRY_AFTER_SECONDS
    redis_service.release_idempotency_lock.assert_awaited_once_with(DEFAULT_IDEMPOTENCY_KEY)


async def test_triage_llm_failure_in_manual_triage_mode_returns_201_with_side_effects(
    async_client: AsyncClient,
) -> None:
    settings = Settings(
        _env_file=None,
        api_key=VALID_API_KEY,
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        llm_fallback_mode="manual_triage",
    )
    db_session = _make_mock_db_session()
    redis_service, claim = _make_fake_redis_service()
    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(side_effect=LLMServiceError("503 upstream"))

    s3_service = AsyncMock(spec=S3AuditService)
    s3_service.upload_audit_payload = AsyncMock(return_value="ef56/audit/2026/12/27/fb.json")
    alert_provider = AsyncMock(spec=BaseAlertProvider)
    alert_provider.send_alert = AsyncMock(return_value=True)

    llm_factory = MagicMock(return_value=llm_provider)
    s3_factory = MagicMock(return_value=s3_service)
    alert_factory = MagicMock(return_value=alert_provider)

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    expected_classification = build_manual_triage_classification().model_dump(mode="json")
    assert body["status"] == "PENDING_MANUAL_TRIAGE"
    assert body["classification"] == expected_classification
    assert body["llm_model"] == "gemini-2.5-flash"
    assert body["s3_audit_key"] == "ef56/audit/2026/12/27/fb.json"
    assert body["webhook_delivered"] is True
    s3_service.upload_audit_payload.assert_awaited_once()
    alert_provider.send_alert.assert_awaited_once()
    assert claim.is_completed is True
    redis_service.save_idempotency_result.assert_awaited_once()


async def test_triage_degrades_gracefully_when_s3_and_alert_fail(
    async_client: AsyncClient,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY, llm_provider="mock")
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service()
    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(
        return_value=LLMResult(
            classification=_make_classification(TicketUrgency.HIGH),
            llm_model="mock",
            latency_ms=2,
        )
    )
    llm_factory = MagicMock(return_value=llm_provider)
    s3_factory = MagicMock(side_effect=RuntimeError("s3 init error"))
    alert_factory = MagicMock(side_effect=RuntimeError("alert init error"))

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=llm_factory,
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    assert body["s3_audit_key"] is None
    assert body["webhook_delivered"] is False
    redis_service.save_idempotency_result.assert_awaited_once()


async def test_triage_degrades_gracefully_when_s3_returns_none_and_alert_returns_false(
    async_client: AsyncClient,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY, llm_provider="mock")
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service()
    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(
        return_value=LLMResult(
            classification=_make_classification(TicketUrgency.CRITICAL),
            llm_model="mock",
            latency_ms=3,
        )
    )
    s3_service = AsyncMock(spec=S3AuditService)
    s3_service.upload_audit_payload = AsyncMock(return_value=None)
    alert_provider = AsyncMock(spec=BaseAlertProvider)
    alert_provider.send_alert = AsyncMock(return_value=False)

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=MagicMock(return_value=llm_provider),
        s3_factory=MagicMock(return_value=s3_service),
        alert_factory=MagicMock(return_value=alert_provider),
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 201
    body = response.json()
    assert body["s3_audit_key"] is None
    assert body["webhook_delivered"] is False


async def test_triage_recovers_existing_ticket_on_integrity_error(
    async_client: AsyncClient,
) -> None:
    existing_ticket = _make_persisted_ticket()
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)
    db_session = _make_mock_db_session()
    db_session.commit = AsyncMock(
        side_effect=IntegrityError("insert", {}, Exception("duplicate key"))
    )
    execute_result = MagicMock()
    execute_result.scalar_one_or_none = MagicMock(return_value=existing_ticket)
    db_session.execute = AsyncMock(return_value=execute_result)

    redis_service, claim = _make_fake_redis_service()
    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(
        return_value=LLMResult(
            classification=_make_classification(TicketUrgency.CRITICAL),
            llm_model="mock",
            latency_ms=1,
        )
    )
    s3_factory = MagicMock()
    alert_factory = MagicMock()

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=MagicMock(return_value=llm_provider),
        s3_factory=s3_factory,
        alert_factory=alert_factory,
    )

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers[IDEMPOTENCY_HIT_HEADER] == "true"
    assert response.json()["id"] == str(existing_ticket.id)
    db_session.rollback.assert_awaited_once()
    assert claim.is_completed is True
    redis_service.save_idempotency_result.assert_awaited_once()
    s3_factory.assert_not_called()
    alert_factory.assert_not_called()


async def test_triage_reraises_integrity_error_when_ticket_not_found(
    async_client: AsyncClient,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)
    db_session = _make_mock_db_session()
    db_session.commit = AsyncMock(
        side_effect=IntegrityError("insert", {}, Exception("unexpected constraint"))
    )
    execute_result = MagicMock()
    execute_result.scalar_one_or_none = MagicMock(return_value=None)
    db_session.execute = AsyncMock(return_value=execute_result)

    redis_service, _ = _make_fake_redis_service()
    llm_provider = AsyncMock(spec=BaseLLMProvider)
    llm_provider.classify = AsyncMock(
        return_value=LLMResult(
            classification=_make_classification(TicketUrgency.CRITICAL),
            llm_model="mock",
            latency_ms=1,
        )
    )

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=MagicMock(return_value=llm_provider),
        s3_factory=MagicMock(),
        alert_factory=MagicMock(),
    )

    try:
        with pytest.raises(IntegrityError):
            await async_client.post(
                "/api/v1/triage",
                headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
                json=SAMPLE_REQUEST_BODY,
            )
    finally:
        app.dependency_overrides.clear()

    db_session.rollback.assert_awaited_once()
    redis_service.release_idempotency_lock.assert_awaited_once_with(DEFAULT_IDEMPOTENCY_KEY)


async def test_triage_auth_rate_limit_and_header_validation(
    async_client: AsyncClient,
) -> None:
    settings = Settings(_env_file=None, api_key=VALID_API_KEY)
    db_session = _make_mock_db_session()
    redis_service, _ = _make_fake_redis_service(rate_limit_allowed=True)

    _install_overrides(
        settings=settings,
        db_session=db_session,
        redis_service=redis_service,
        llm_factory=MagicMock(),
        s3_factory=MagicMock(),
        alert_factory=MagicMock(),
    )

    try:
        missing_key = await async_client.post(
            "/api/v1/triage",
            headers={"Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
        invalid_key = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": "wrong-key", "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
        missing_idemp = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
        blank_idemp = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": "   "},
            json=SAMPLE_REQUEST_BODY,
        )
        redis_service.check_rate_limit = AsyncMock(return_value=False)
        throttled = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": VALID_API_KEY, "Idempotency-Key": DEFAULT_IDEMPOTENCY_KEY},
            json=SAMPLE_REQUEST_BODY,
        )
    finally:
        app.dependency_overrides.clear()

    assert missing_key.status_code == 401
    assert invalid_key.status_code == 401
    assert missing_idemp.status_code == 422
    assert blank_idemp.status_code == 400
    assert throttled.status_code == 429
    assert throttled.headers["retry-after"] == str(RATE_LIMIT_WINDOW_SECONDS)
