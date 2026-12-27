from unittest.mock import AsyncMock, patch

import pytest

from app.services.redis_service import (
    IDEMPOTENCY_CACHE_TTL_SECONDS,
    IDEMPOTENCY_PROCESSING_SENTINEL,
    IdempotencyStatus,
    RedisService,
    redis_client_context,
)


async def test_redis_client_context_closes_client_on_exit() -> None:
    mock_client = AsyncMock()
    mock_client.aclose = AsyncMock()

    with patch("app.services.redis_service.redis.from_url", return_value=mock_client):
        async with redis_client_context("redis://localhost:6379/0") as client:
            assert client is mock_client

    mock_client.aclose.assert_awaited_once()


async def test_redis_client_context_closes_client_on_error() -> None:
    mock_client = AsyncMock()
    mock_client.aclose = AsyncMock()

    with (
        patch("app.services.redis_service.redis.from_url", return_value=mock_client),
        pytest.raises(RuntimeError, match="boom"),
    ):
        async with redis_client_context("redis://localhost:6379/0"):
            raise RuntimeError("boom")

    mock_client.aclose.assert_awaited_once()


async def test_ping_returns_true_on_success() -> None:
    mock_client = AsyncMock()
    mock_client.ping = AsyncMock(return_value=True)
    service = RedisService(client=mock_client)

    assert await service.ping() is True


async def test_ping_returns_false_on_error() -> None:
    mock_client = AsyncMock()
    mock_client.ping = AsyncMock(side_effect=ConnectionError("down"))
    service = RedisService(client=mock_client)

    assert await service.ping() is False


async def test_check_rate_limit_allows_within_limit_and_hashes_api_key() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=3)
    service = RedisService(client=mock_client, rate_limit_per_minute=3)

    allowed = await service.check_rate_limit("super-secret-api-key")

    assert allowed is True
    called_key = mock_client.eval.await_args.args[2]
    assert called_key.startswith("rate:")
    assert "super-secret-api-key" not in called_key


async def test_check_rate_limit_rejects_above_limit() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=4)
    service = RedisService(client=mock_client, rate_limit_per_minute=3)

    allowed = await service.check_rate_limit("super-secret-api-key")

    assert allowed is False


async def test_claim_idempotency_acquired_and_completed_saves_cache_without_release() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=[1, ""])
    mock_client.set = AsyncMock()
    mock_client.delete = AsyncMock()
    service = RedisService(client=mock_client)

    async with service.claim_idempotency("evt-1") as claim:
        assert claim.status is IdempotencyStatus.ACQUIRED
        assert claim.is_acquired is True
        assert claim.is_in_progress is False
        assert claim.is_cached is False
        await claim.complete('{"id":"123"}')

    mock_client.set.assert_awaited_once_with(
        "idemp:evt-1",
        '{"id":"123"}',
        ex=IDEMPOTENCY_CACHE_TTL_SECONDS,
    )
    mock_client.delete.assert_not_awaited()


async def test_claim_idempotency_auto_releases_lock_on_exception() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=[1, ""])
    mock_client.delete = AsyncMock()
    service = RedisService(client=mock_client)

    with pytest.raises(ValueError, match="llm failure"):
        async with service.claim_idempotency("evt-2") as claim:
            assert claim.is_acquired is True
            raise ValueError("llm failure")

    mock_client.delete.assert_awaited_once_with("idemp:evt-2")


async def test_claim_idempotency_auto_releases_lock_when_exited_without_complete() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=[1, ""])
    mock_client.delete = AsyncMock()
    service = RedisService(client=mock_client)

    async with service.claim_idempotency("evt-3") as claim:
        assert claim.is_acquired is True

    mock_client.delete.assert_awaited_once_with("idemp:evt-3")


async def test_claim_idempotency_in_progress_does_not_release_or_allow_complete() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=[0, IDEMPOTENCY_PROCESSING_SENTINEL])
    mock_client.delete = AsyncMock()
    service = RedisService(client=mock_client)

    async with service.claim_idempotency("evt-4") as claim:
        assert claim.status is IdempotencyStatus.IN_PROGRESS
        assert claim.is_in_progress is True
        assert claim.cached_payload is None
        with pytest.raises(RuntimeError, match="not acquired"):
            await claim.complete('{"id":"123"}')
        await claim.release()

    mock_client.delete.assert_not_awaited()


async def test_acquire_idempotency_lock_returns_expected_tuples() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(
        side_effect=[
            [1, ""],
            [0, IDEMPOTENCY_PROCESSING_SENTINEL],
            [0, '{"id":"cached-1"}'],
        ]
    )
    service = RedisService(client=mock_client)

    assert await service.acquire_idempotency_lock("evt-a") == (True, None)
    assert await service.acquire_idempotency_lock("evt-a") == (
        False,
        IDEMPOTENCY_PROCESSING_SENTINEL,
    )
    assert await service.acquire_idempotency_lock("evt-a") == (False, '{"id":"cached-1"}')


async def test_claim_idempotency_cached_returns_payload_without_release() -> None:
    mock_client = AsyncMock()
    mock_client.eval = AsyncMock(return_value=[0, '{"id":"cached-1"}'])
    mock_client.delete = AsyncMock()
    service = RedisService(client=mock_client)

    async with service.claim_idempotency("evt-5") as claim:
        assert claim.status is IdempotencyStatus.CACHED
        assert claim.is_cached is True
        assert claim.cached_payload == '{"id":"cached-1"}'

    mock_client.delete.assert_not_awaited()
