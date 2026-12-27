from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.pool import NullPool

from app.config import Settings, get_settings
from app.database import check_database_connection, create_db_engine, get_db
from app.dependencies import get_redis_service
from app.main import app
from app.services.redis_service import RedisService, check_redis_connection


def test_create_db_engine_pool_strategy() -> None:
    dev_engine = create_db_engine(Settings(_env_file=None, environment="development"))
    prod_engine = create_db_engine(Settings(_env_file=None, environment="production"))

    assert not isinstance(dev_engine.pool, NullPool)
    assert isinstance(prod_engine.pool, NullPool)


async def test_get_db_yields_session() -> None:
    mock_session = AsyncMock()
    mock_context = AsyncMock()
    mock_context.__aenter__.return_value = mock_session
    mock_context.__aexit__.return_value = None

    with patch("app.database.async_session_factory", return_value=mock_context):
        sessions = [session async for session in get_db()]

    assert sessions == [mock_session]


async def test_check_database_connection_success() -> None:
    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=MagicMock())

    result = await check_database_connection(mock_session)

    assert result is True
    mock_session.execute.assert_awaited_once()


async def test_check_database_connection_failure() -> None:
    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(side_effect=RuntimeError("database unreachable"))

    result = await check_database_connection(mock_session)

    assert result is False


async def test_check_redis_connection_success() -> None:
    mock_client = AsyncMock()
    mock_client.ping = AsyncMock(return_value=True)
    mock_client.aclose = AsyncMock()

    with patch("app.services.redis_service.redis.from_url", return_value=mock_client):
        result = await check_redis_connection("redis://localhost:6379/0")

    assert result is True
    mock_client.ping.assert_awaited_once()
    mock_client.aclose.assert_awaited_once()


async def test_check_redis_connection_failure() -> None:
    mock_client = AsyncMock()
    mock_client.ping = AsyncMock(side_effect=ConnectionError("redis unreachable"))
    mock_client.aclose = AsyncMock()

    with patch("app.services.redis_service.redis.from_url", return_value=mock_client):
        result = await check_redis_connection("redis://localhost:6379/0")

    assert result is False
    mock_client.aclose.assert_awaited_once()


@pytest.mark.parametrize(
    ("postgres_ok", "redis_ok", "expected_code", "expected_status"),
    [
        (True, True, 200, "ok"),
        (False, True, 503, "degraded"),
        (True, False, 503, "degraded"),
    ],
)
async def test_health_endpoint_statuses(
    async_client: AsyncClient,
    postgres_ok: bool,
    redis_ok: bool,
    expected_code: int,
    expected_status: str,
) -> None:
    mock_session = AsyncMock(spec=AsyncSession)
    mock_redis_service = AsyncMock(spec=RedisService)
    mock_redis_service.ping = AsyncMock(return_value=redis_ok)

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        yield mock_session

    async def override_get_redis_service() -> AsyncGenerator[RedisService, None]:
        yield mock_redis_service

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_redis_service] = override_get_redis_service
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, environment="test")

    try:
        with patch(
            "app.api.v1.health.check_database_connection",
            new=AsyncMock(return_value=postgres_ok),
        ):
            response = await async_client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == expected_code
    assert response.json() == {
        "status": expected_status,
        "environment": "test",
        "services": {
            "api": "up",
            "postgres": "up" if postgres_ok else "down",
            "redis": "up" if redis_ok else "down",
        },
    }
