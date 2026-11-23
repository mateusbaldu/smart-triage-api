from unittest.mock import AsyncMock, MagicMock, patch

from httpx import AsyncClient
from sqlalchemy.pool import NullPool

from app.api.v1.health import check_redis_connection
from app.config import Settings, get_settings
from app.database import check_database_connection, create_db_engine, get_db
from app.main import app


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


async def test_health_endpoint_ok(async_client: AsyncClient) -> None:
    mock_session = AsyncMock()

    async def override_get_db():
        yield mock_session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, environment="test")

    try:
        with (
            patch("app.api.v1.health.check_database_connection", new=AsyncMock(return_value=True)),
            patch("app.api.v1.health.check_redis_connection", new=AsyncMock(return_value=True)),
        ):
            response = await async_client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "environment": "test",
        "services": {
            "api": "up",
            "postgres": "up",
            "redis": "up",
        },
    }


async def test_health_endpoint_degraded_when_postgres_down(async_client: AsyncClient) -> None:
    mock_session = AsyncMock()

    async def override_get_db():
        yield mock_session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, environment="test")

    try:
        with (
            patch("app.api.v1.health.check_database_connection", new=AsyncMock(return_value=False)),
            patch("app.api.v1.health.check_redis_connection", new=AsyncMock(return_value=True)),
        ):
            response = await async_client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "environment": "test",
        "services": {
            "api": "up",
            "postgres": "down",
            "redis": "up",
        },
    }


async def test_health_endpoint_degraded_when_redis_down(async_client: AsyncClient) -> None:
    mock_session = AsyncMock()

    async def override_get_db():
        yield mock_session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, environment="test")

    try:
        with (
            patch("app.api.v1.health.check_database_connection", new=AsyncMock(return_value=True)),
            patch("app.api.v1.health.check_redis_connection", new=AsyncMock(return_value=False)),
        ):
            response = await async_client.get("/health")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "environment": "test",
        "services": {
            "api": "up",
            "postgres": "up",
            "redis": "down",
        },
    }
