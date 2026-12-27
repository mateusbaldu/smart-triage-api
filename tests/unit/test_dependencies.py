from collections.abc import AsyncGenerator
from typing import Annotated
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Depends, FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from hypothesis import given
from hypothesis import strategies as st

from app.config import Settings, get_settings
from app.dependencies import (
    enforce_rate_limit,
    get_alert_provider_factory,
    get_llm_provider_factory,
    get_redis_service,
    get_s3_audit_service_factory,
    require_idempotency_key,
    verify_api_key,
)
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


def test_require_idempotency_key_strips_valid_header() -> None:
    assert require_idempotency_key("  evt_20261227_001  ") == "evt_20261227_001"


@pytest.mark.parametrize(
    "raw_key",
    ["   ", "\t", "evt\n123", "evt\r123", "evt\x00123", "evt\x7f123"],
)
def test_require_idempotency_key_rejects_blank_or_control_chars(raw_key: str) -> None:
    with pytest.raises(HTTPException) as exc_info:
        require_idempotency_key(raw_key)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Invalid or blank Idempotency-Key header"


@given(
    st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        min_size=1,
        max_size=255,
    )
)
def test_require_idempotency_key_property_printable_ascii(raw_key: str) -> None:
    if raw_key.strip():
        assert require_idempotency_key(raw_key) == raw_key.strip()
    else:
        with pytest.raises(HTTPException) as exc_info:
            require_idempotency_key(raw_key)
        assert exc_info.value.status_code == 400


@given(
    prefix=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        max_size=20,
    ),
    ctrl=st.one_of(
        st.characters(min_codepoint=0, max_codepoint=31),
        st.just("\x7f"),
    ),
    suffix=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        max_size=20,
    ),
)
def test_require_idempotency_key_property_rejects_control_chars(
    prefix: str,
    ctrl: str,
    suffix: str,
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        require_idempotency_key(f"{prefix}{ctrl}{suffix}")
    assert exc_info.value.status_code == 400


def test_get_llm_provider_factory_invokes_lazily() -> None:
    settings = Settings(_env_file=None, llm_provider="mock")
    sentinel = MagicMock()

    with patch("app.dependencies.get_llm_provider", return_value=sentinel) as mock_get:
        factory = get_llm_provider_factory(settings)
        mock_get.assert_not_called()
        assert factory() is sentinel
        mock_get.assert_called_once_with(settings)


def test_get_s3_audit_service_factory_invokes_lazily() -> None:
    settings = Settings(_env_file=None)
    sentinel = MagicMock()

    with patch("app.dependencies.get_s3_audit_service", return_value=sentinel) as mock_get:
        factory = get_s3_audit_service_factory(settings)
        mock_get.assert_not_called()
        assert factory() is sentinel
        mock_get.assert_called_once_with(settings)


def test_get_alert_provider_factory_invokes_lazily() -> None:
    settings = Settings(_env_file=None, alert_provider="slack")
    sentinel = MagicMock()

    with patch("app.dependencies.get_alert_provider", return_value=sentinel) as mock_get:
        factory = get_alert_provider_factory(settings)
        mock_get.assert_not_called()
        assert factory() is sentinel
        mock_get.assert_called_once_with(settings)
