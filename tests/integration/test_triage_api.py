import asyncio
import json
import os
import uuid
from collections.abc import AsyncGenerator, Callable
from typing import Any, Literal

from httpx import AsyncClient
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.v1.triage import IDEMPOTENCY_HIT_HEADER, LLM_UNAVAILABLE_RETRY_AFTER_SECONDS
from app.config import Settings, get_settings
from app.database import create_db_engine, get_db
from app.dependencies import (
    get_alert_provider_factory,
    get_llm_provider_factory,
    get_s3_audit_service_factory,
)
from app.main import app
from app.models.ticket import Ticket
from app.schemas.ticket import (
    LLMClassification,
    TicketCategory,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
    TriageRequest,
)
from app.services.llm_service import BaseLLMProvider, LLMServiceError, MockLLMProvider
from app.services.redis_service import (
    IDEMPOTENCY_CACHE_TTL_SECONDS,
    IDEMPOTENCY_LOCK_TTL_SECONDS,
    IDEMPOTENCY_PROCESSING_SENTINEL,
    RATE_LIMIT_WINDOW_SECONDS,
    RedisService,
    redis_client_context,
)
from app.services.s3_service import S3AuditService, create_s3_client
from app.services.webhook_service import AlertPayload, BaseAlertProvider

CRITICAL_PAYLOAD: dict[str, Any] = {
    "source": "support_form",
    "sender": "carlos.silva@empresa-cliente.com.br",
    "subject": "Sistema de faturamento fora do ar apos atualizacao",
    "message": "Desde as 09h nao conseguimos emitir notas fiscais. 40 caminhoes parados urgente!",
    "metadata": {"company_id": "comp_98765", "plan": "enterprise"},
}


class FailingLLMProvider(BaseLLMProvider):
    def __init__(self, message: str = "upstream LLM unavailable") -> None:
        super().__init__(model="failing-llm", max_retries=0, retry_delay_seconds=0.0)
        self._message = message

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        raise LLMServiceError(self._message)


class SlowMockLLMProvider(MockLLMProvider):
    def __init__(self, delay_seconds: float = 0.25) -> None:
        super().__init__(model="mock")
        self._delay_seconds = delay_seconds

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        await asyncio.sleep(self._delay_seconds)
        return await super()._classify(request)


class RecordingAlertProvider(BaseAlertProvider):
    def __init__(self) -> None:
        super().__init__(max_retries=0, retry_delay_seconds=0.0)
        self.received: list[AlertPayload] = []

    def _build_target_and_payload(self, alert: AlertPayload) -> tuple[str, dict[str, Any]] | None:
        return None

    async def send_alert(self, alert: AlertPayload) -> bool:
        if not alert.is_eligible:
            return False
        self.received.append(alert)
        return True


def _build_integration_settings(
    *,
    api_key: str | None = None,
    rate_limit_per_minute: int = 30,
    llm_fallback_mode: Literal["error", "manual_triage"] = "error",
) -> Settings:
    return Settings(
        _env_file=None,
        environment="test",
        db_use_null_pool=True,
        api_key=api_key or f"it-key-{uuid.uuid4().hex}",
        rate_limit_per_minute=rate_limit_per_minute,
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+asyncpg://postgres:postgres@localhost:5433/smart_triage",
        ),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        llm_provider="mock",
        llm_model="gemini-2.5-flash",
        llm_fallback_mode=llm_fallback_mode,
        s3_bucket_name=os.getenv("S3_BUCKET_NAME", "smart-triage-audit"),
        s3_endpoint_url=os.getenv("S3_ENDPOINT_URL", "http://localhost:9000"),
        s3_region=os.getenv("S3_REGION", "us-east-1"),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        alert_provider="slack",
    )


def _configure_app(
    settings: Settings,
    engine: AsyncEngine,
    s3_service: S3AuditService,
    llm_factory: Callable[[], BaseLLMProvider],
    alert_provider: BaseAlertProvider,
) -> async_sessionmaker[AsyncSession]:
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm_provider_factory] = lambda: llm_factory
    app.dependency_overrides[get_s3_audit_service_factory] = lambda: lambda: s3_service
    app.dependency_overrides[get_alert_provider_factory] = lambda: lambda: alert_provider
    return session_factory


async def _cleanup_resources(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    engine: AsyncEngine,
    settings: Settings,
    s3_service: S3AuditService,
    idempotency_keys: list[str],
    s3_keys: list[str],
) -> None:
    try:
        if idempotency_keys:
            async with session_factory() as session:
                await session.execute(
                    delete(Ticket).where(Ticket.idempotency_key.in_(idempotency_keys))
                )
                await session.commit()

        async with redis_client_context(settings.redis_url) as client:
            redis_keys_to_delete = [f"idemp:{key}" for key in idempotency_keys]
            hashed_prefix = RedisService._hash_api_key(settings.api_key)
            rate_keys = await client.keys(f"rate:{hashed_prefix}:*")
            redis_keys_to_delete.extend(rate_keys)
            if redis_keys_to_delete:
                await client.delete(*redis_keys_to_delete)

        for s3_key in s3_keys:
            await s3_service.delete_audit_payload(s3_key)
    finally:
        app.dependency_overrides.clear()
        await engine.dispose()


async def test_triage_end_to_end_creates_ticket_audits_minio_and_caches_redis(
    async_client: AsyncClient,
) -> None:
    settings = _build_integration_settings()
    engine = create_db_engine(settings)
    s3_service = S3AuditService(
        bucket_name=settings.s3_bucket_name,
        client=create_s3_client(settings),
    )
    alert_provider = RecordingAlertProvider()
    session_factory = _configure_app(
        settings=settings,
        engine=engine,
        s3_service=s3_service,
        llm_factory=lambda: MockLLMProvider(model="mock"),
        alert_provider=alert_provider,
    )
    key = f"evt_it_create_{uuid.uuid4().hex}"
    s3_keys: list[str] = []

    try:
        first = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert first.status_code == 201
        first_body = first.json()
        assert first_body["status"] == "CLASSIFIED"
        assert first_body["classification"]["urgency"] == "CRITICAL"
        assert first_body["llm_model"] == "mock"
        assert first_body["webhook_delivered"] is True
        assert first_body["s3_audit_key"] is not None
        s3_keys.append(first_body["s3_audit_key"])

        assert len(alert_provider.received) == 1
        assert str(alert_provider.received[0].ticket_id) == first_body["id"]

        async with session_factory() as session:
            result = await session.execute(select(Ticket).where(Ticket.idempotency_key == key))
            stored = result.scalar_one()
            assert str(stored.id) == first_body["id"]
            assert stored.status is TicketStatus.CLASSIFIED
            assert stored.urgency is TicketUrgency.CRITICAL
            assert stored.webhook_delivered is True
            assert stored.s3_audit_key == first_body["s3_audit_key"]

        stored_audit = await s3_service.get_audit_payload(first_body["s3_audit_key"])
        assert stored_audit["ticket_id"] == first_body["id"]
        assert stored_audit["subject"] == CRITICAL_PAYLOAD["subject"]
        assert stored_audit["metadata"] == CRITICAL_PAYLOAD["metadata"]
        assert stored_audit["classification"]["urgency"] == "CRITICAL"

        async with redis_client_context(settings.redis_url) as client:
            cached_raw = await client.get(f"idemp:{key}")
            ttl = await client.ttl(f"idemp:{key}")
            assert cached_raw is not None
            assert json.loads(cached_raw)["id"] == first_body["id"]
            assert IDEMPOTENCY_LOCK_TTL_SECONDS < ttl <= IDEMPOTENCY_CACHE_TTL_SECONDS

        replay = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert replay.status_code == 200
        assert replay.headers[IDEMPOTENCY_HIT_HEADER] == "true"
        assert replay.json() == first_body
        assert len(alert_provider.received) == 1

        async with session_factory() as session:
            rows = (
                (await session.execute(select(Ticket).where(Ticket.idempotency_key == key)))
                .scalars()
                .all()
            )
            assert len(rows) == 1
    finally:
        await _cleanup_resources(
            session_factory=session_factory,
            engine=engine,
            settings=settings,
            s3_service=s3_service,
            idempotency_keys=[key],
            s3_keys=s3_keys,
        )


async def test_triage_returns_409_when_processing_lock_is_active(
    async_client: AsyncClient,
) -> None:
    settings = _build_integration_settings()
    engine = create_db_engine(settings)
    s3_service = S3AuditService(
        bucket_name=settings.s3_bucket_name,
        client=create_s3_client(settings),
    )
    alert_provider = RecordingAlertProvider()
    session_factory = _configure_app(
        settings=settings,
        engine=engine,
        s3_service=s3_service,
        llm_factory=lambda: MockLLMProvider(model="mock"),
        alert_provider=alert_provider,
    )
    key = f"evt_it_lock_{uuid.uuid4().hex}"

    try:
        async with redis_client_context(settings.redis_url) as client:
            await client.set(f"idemp:{key}", IDEMPOTENCY_PROCESSING_SENTINEL, ex=60)

        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert response.status_code == 409
        assert alert_provider.received == []
    finally:
        await _cleanup_resources(
            session_factory=session_factory,
            engine=engine,
            settings=settings,
            s3_service=s3_service,
            idempotency_keys=[key],
            s3_keys=[],
        )


async def test_triage_concurrent_requests_have_single_201_winner(
    async_client: AsyncClient,
) -> None:
    settings = _build_integration_settings()
    engine = create_db_engine(settings)
    s3_service = S3AuditService(
        bucket_name=settings.s3_bucket_name,
        client=create_s3_client(settings),
    )
    alert_provider = RecordingAlertProvider()
    session_factory = _configure_app(
        settings=settings,
        engine=engine,
        s3_service=s3_service,
        llm_factory=lambda: SlowMockLLMProvider(delay_seconds=0.25),
        alert_provider=alert_provider,
    )
    key = f"evt_it_race_{uuid.uuid4().hex}"
    s3_keys: list[str] = []

    try:
        responses = await asyncio.gather(
            *(
                async_client.post(
                    "/api/v1/triage",
                    headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
                    json=CRITICAL_PAYLOAD,
                )
                for _ in range(3)
            )
        )
        status_codes = [resp.status_code for resp in responses]
        assert status_codes.count(201) == 1
        assert status_codes.count(409) == 2

        winner = next(resp for resp in responses if resp.status_code == 201)
        winner_key = winner.json().get("s3_audit_key")
        if winner_key:
            s3_keys.append(winner_key)
        assert len(alert_provider.received) == 1
    finally:
        await _cleanup_resources(
            session_factory=session_factory,
            engine=engine,
            settings=settings,
            s3_service=s3_service,
            idempotency_keys=[key],
            s3_keys=s3_keys,
        )


async def test_triage_enforces_rate_limit_and_api_key_auth(
    async_client: AsyncClient,
) -> None:
    settings = _build_integration_settings(rate_limit_per_minute=2)
    engine = create_db_engine(settings)
    s3_service = S3AuditService(
        bucket_name=settings.s3_bucket_name,
        client=create_s3_client(settings),
    )
    alert_provider = RecordingAlertProvider()
    session_factory = _configure_app(
        settings=settings,
        engine=engine,
        s3_service=s3_service,
        llm_factory=lambda: MockLLMProvider(model="mock"),
        alert_provider=alert_provider,
    )
    keys = [f"evt_it_rl_{uuid.uuid4().hex}" for _ in range(3)]
    s3_keys: list[str] = []

    try:
        missing_auth = await async_client.post(
            "/api/v1/triage",
            headers={"Idempotency-Key": keys[0]},
            json=CRITICAL_PAYLOAD,
        )
        wrong_auth = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": "invalid-key", "Idempotency-Key": keys[0]},
            json=CRITICAL_PAYLOAD,
        )
        assert missing_auth.status_code == 401
        assert wrong_auth.status_code == 401

        first = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": keys[0]},
            json=CRITICAL_PAYLOAD,
        )
        second = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": keys[1]},
            json=CRITICAL_PAYLOAD,
        )
        third = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": keys[2]},
            json=CRITICAL_PAYLOAD,
        )

        assert first.status_code == 201
        assert second.status_code == 201
        if first.json().get("s3_audit_key"):
            s3_keys.append(first.json()["s3_audit_key"])
        if second.json().get("s3_audit_key"):
            s3_keys.append(second.json()["s3_audit_key"])
        assert third.status_code == 429
        assert third.headers["retry-after"] == str(RATE_LIMIT_WINDOW_SECONDS)
    finally:
        await _cleanup_resources(
            session_factory=session_factory,
            engine=engine,
            settings=settings,
            s3_service=s3_service,
            idempotency_keys=keys,
            s3_keys=s3_keys,
        )


async def test_triage_llm_error_fallback_releases_lock_and_permits_retry(
    async_client: AsyncClient,
) -> None:
    settings = _build_integration_settings(llm_fallback_mode="error")
    engine = create_db_engine(settings)
    s3_service = S3AuditService(
        bucket_name=settings.s3_bucket_name,
        client=create_s3_client(settings),
    )
    alert_provider = RecordingAlertProvider()
    active_provider: dict[str, BaseLLMProvider] = {"current": FailingLLMProvider()}
    session_factory = _configure_app(
        settings=settings,
        engine=engine,
        s3_service=s3_service,
        llm_factory=lambda: active_provider["current"],
        alert_provider=alert_provider,
    )
    key = f"evt_it_err_{uuid.uuid4().hex}"
    s3_keys: list[str] = []

    try:
        failed = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert failed.status_code == 503
        assert failed.headers["retry-after"] == LLM_UNAVAILABLE_RETRY_AFTER_SECONDS

        async with redis_client_context(settings.redis_url) as client:
            assert await client.get(f"idemp:{key}") is None

        async with session_factory() as session:
            row = (
                await session.execute(select(Ticket).where(Ticket.idempotency_key == key))
            ).scalar_one_or_none()
            assert row is None

        active_provider["current"] = MockLLMProvider(model="mock")
        retried = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert retried.status_code == 201
        if retried.json().get("s3_audit_key"):
            s3_keys.append(retried.json()["s3_audit_key"])
    finally:
        await _cleanup_resources(
            session_factory=session_factory,
            engine=engine,
            settings=settings,
            s3_service=s3_service,
            idempotency_keys=[key],
            s3_keys=s3_keys,
        )


async def test_triage_manual_triage_fallback_persists_audits_alerts_and_caches(
    async_client: AsyncClient,
) -> None:
    settings = _build_integration_settings(llm_fallback_mode="manual_triage")
    engine = create_db_engine(settings)
    s3_service = S3AuditService(
        bucket_name=settings.s3_bucket_name,
        client=create_s3_client(settings),
    )
    alert_provider = RecordingAlertProvider()
    session_factory = _configure_app(
        settings=settings,
        engine=engine,
        s3_service=s3_service,
        llm_factory=lambda: FailingLLMProvider(),
        alert_provider=alert_provider,
    )
    key = f"evt_it_manual_{uuid.uuid4().hex}"
    s3_keys: list[str] = []

    try:
        response = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert response.status_code == 201
        body = response.json()
        assert body["status"] == "PENDING_MANUAL_TRIAGE"
        assert body["classification"]["urgency"] == "HIGH"
        assert body["classification"]["category"] == "OTHER"
        assert body["classification"]["sentiment"] == "NEUTRAL"
        assert body["classification"]["confidence_score"] == 0.0
        assert body["classification"]["suggested_team"] == "Manual Triage"
        assert body["webhook_delivered"] is True
        assert body["s3_audit_key"] is not None
        s3_keys.append(body["s3_audit_key"])

        assert len(alert_provider.received) == 1
        assert alert_provider.received[0].status is TicketStatus.PENDING_MANUAL_TRIAGE

        async with session_factory() as session:
            stored = (
                await session.execute(select(Ticket).where(Ticket.idempotency_key == key))
            ).scalar_one()
            assert stored.status is TicketStatus.PENDING_MANUAL_TRIAGE
            assert stored.urgency is TicketUrgency.HIGH
            assert stored.category is TicketCategory.OTHER
            assert stored.sentiment is TicketSentiment.NEUTRAL
            assert stored.confidence_score == 0.0
            assert stored.suggested_team == "Manual Triage"
            assert stored.webhook_delivered is True

        audit_payload = await s3_service.get_audit_payload(body["s3_audit_key"])
        assert audit_payload["status"] == "PENDING_MANUAL_TRIAGE"
        assert audit_payload["classification"]["suggested_team"] == "Manual Triage"

        replay = await async_client.post(
            "/api/v1/triage",
            headers={"X-API-Key": settings.api_key, "Idempotency-Key": key},
            json=CRITICAL_PAYLOAD,
        )
        assert replay.status_code == 200
        assert replay.headers[IDEMPOTENCY_HIT_HEADER] == "true"
        assert replay.json() == body
        assert len(alert_provider.received) == 1
    finally:
        await _cleanup_resources(
            session_factory=session_factory,
            engine=engine,
            settings=settings,
            s3_service=s3_service,
            idempotency_keys=[key],
            s3_keys=s3_keys,
        )
