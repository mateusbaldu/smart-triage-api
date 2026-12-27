from collections.abc import AsyncGenerator
from typing import Annotated
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import Depends, FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from app.config import Settings, get_settings
from app.dependencies import enforce_rate_limit, get_redis_service, verify_api_key
from app.services.redis_service import RATE_LIMIT_WINDOW_SECONDS, RedisService


def test_verify_api_key_accepts_valid_key() -> None:
    settings = Settings(_env_file=None, api_key="secret-123")

    result = verify_api_key(settings=settings, x_api_key="secret-123")

    assert result == "secret-123"


@pytest.mark.parametrize("header_value", [None, "", "wrong-key"])
def test_verify_api_key_rejects_missing_or_invalid_key(header_value: str | None) -> None:
    settings = Settings(_env_file=None, api_key="secret-123")

    with pytest.raises(HTTPException) as exc_info:
        verify_api_key(settings=settings, x_api_key=header_value)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Invalid or missing API key"


async def test_get_redis_service_yields_configured_service_and_closes_client() -> None:
    mock_client = AsyncMock()
    mock_client.aclose = AsyncMock()
    settings = Settings(
        _env_file=None,
        redis_url="redis://localhost:6379/0",
        rate_limit_per_minute=45,
    )

    with patch("app.services.redis_service.redis.from_url", return_value=mock_client):
        services = [service async for service in get_redis_service(settings)]

    assert len(services) == 1
    assert isinstance(services[0], RedisService)
    mock_client.aclose.assert_awaited_once()


async def test_enforce_rate_limit_allows_when_under_limit() -> None:
    mock_redis_service = AsyncMock(spec=RedisService)
    mock_redis_service.check_rate_limit = AsyncMock(return_value=True)

    result = await enforce_rate_limit(api_key="secret-123", redis_service=mock_redis_service)

    assert result == "secret-123"
    mock_redis_service.check_rate_limit.assert_awaited_once_with("secret-123")


async def test_enforce_rate_limit_raises_429_when_exceeded() -> None:
    mock_redis_service = AsyncMock(spec=RedisService)
    mock_redis_service.check_rate_limit = AsyncMock(return_value=False)

    with pytest.raises(HTTPException) as exc_info:
        await enforce_rate_limit(api_key="secret-123", redis_service=mock_redis_service)

    assert exc_info.value.status_code == 429
    assert exc_info.value.detail == "Rate limit exceeded"
    assert exc_info.value.headers == {"Retry-After": str(RATE_LIMIT_WINDOW_SECONDS)}


async def test_protected_route_with_enforce_rate_limit_dependency() -> None:
    test_app = FastAPI()

    @test_app.get("/protected")
    async def protected_endpoint(
        api_key: Annotated[str, Depends(enforce_rate_limit)],
    ) -> dict[str, str]:
        return {"api_key": api_key}

    mock_redis_service = AsyncMock(spec=RedisService)
    mock_redis_service.check_rate_limit = AsyncMock(side_effect=[True, False])

    async def override_redis_service() -> AsyncGenerator[RedisService, None]:
        yield mock_redis_service

    test_app.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None,
        api_key="valid-key",
    )
    test_app.dependency_overrides[get_redis_service] = override_redis_service

    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        unauthorized = await client.get("/protected")
        allowed = await client.get("/protected", headers={"X-API-Key": "valid-key"})
        throttled = await client.get("/protected", headers={"X-API-Key": "valid-key"})

    assert unauthorized.status_code == 401
    assert allowed.status_code == 200
    assert allowed.json() == {"api_key": "valid-key"}
    assert throttled.status_code == 429
    assert throttled.headers["retry-after"] == str(RATE_LIMIT_WINDOW_SECONDS)
