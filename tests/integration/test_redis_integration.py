import asyncio
import json
import uuid

import pytest

from app.config import Settings
from app.services.redis_service import (
    IdempotencyStatus,
    RedisService,
    redis_client_context,
)


async def test_concurrent_idempotency_claims_allow_only_single_winner() -> None:
    settings = Settings(_env_file=None, environment="test")
    key = f"test-race-{uuid.uuid4().hex}"
    ready_event = asyncio.Event()
    acquired_statuses: list[IdempotencyStatus] = []

    async def worker() -> None:
        async with redis_client_context(settings.redis_url) as client:
            service = RedisService(client=client)
            async with service.claim_idempotency(key) as claim:
                acquired_statuses.append(claim.status)
                if claim.is_acquired:
                    ready_event.set()
                    await asyncio.sleep(0.15)
                    await claim.complete(json.dumps({"winner": True}))
                else:
                    await ready_event.wait()

    try:
        await asyncio.gather(*(worker() for _ in range(5)))
    finally:
        async with redis_client_context(settings.redis_url) as cleanup_client:
            await cleanup_client.delete(f"idemp:{key}")

    assert acquired_statuses.count(IdempotencyStatus.ACQUIRED) == 1
    assert acquired_statuses.count(IdempotencyStatus.IN_PROGRESS) == 4


async def test_idempotency_complete_caches_payload_and_sets_ttl() -> None:
    settings = Settings(_env_file=None, environment="test")
    key = f"test-cache-{uuid.uuid4().hex}"
    payload = json.dumps({"ticket_id": "t-1", "status": "CLASSIFIED"})

    async with redis_client_context(settings.redis_url) as client:
        service = RedisService(client=client)
        try:
            async with service.claim_idempotency(key) as first_claim:
                assert first_claim.is_acquired is True
                await first_claim.complete(payload)

            async with service.claim_idempotency(key) as second_claim:
                assert second_claim.is_cached is True
                assert second_claim.cached_payload == payload

            ttl = await client.ttl(f"idemp:{key}")
            assert ttl > 0
        finally:
            await client.delete(f"idemp:{key}")


async def test_idempotency_auto_releases_lock_after_exception() -> None:
    settings = Settings(_env_file=None, environment="test")
    key = f"test-release-{uuid.uuid4().hex}"

    async with redis_client_context(settings.redis_url) as client:
        service = RedisService(client=client)
        try:
            with pytest.raises(RuntimeError, match="transient provider error"):
                async with service.claim_idempotency(key) as failed_claim:
                    assert failed_claim.is_acquired is True
                    raise RuntimeError("transient provider error")

            async with service.claim_idempotency(key) as retry_claim:
                assert retry_claim.is_acquired is True
                await retry_claim.complete(json.dumps({"retried": True}))
        finally:
            await client.delete(f"idemp:{key}")


async def test_acquire_idempotency_lock_lifecycle_against_real_redis() -> None:
    settings = Settings(_env_file=None, environment="test")
    key = f"test-lock-{uuid.uuid4().hex}"
    payload = json.dumps({"ticket_id": "t-lock", "status": "CLASSIFIED"})

    async with redis_client_context(settings.redis_url) as client:
        service = RedisService(client=client)
        try:
            assert await service.acquire_idempotency_lock(key) == (True, None)
            assert await service.acquire_idempotency_lock(key) == (False, "PROCESSING")

            await service.save_idempotency_result(key, payload)
            assert await service.acquire_idempotency_lock(key) == (False, payload)

            await service.release_idempotency_lock(key)
            assert await service.acquire_idempotency_lock(key) == (True, None)
        finally:
            await client.delete(f"idemp:{key}")


async def test_rate_limit_enforces_threshold_sets_ttl_and_hides_raw_key() -> None:
    settings = Settings(_env_file=None, environment="test")
    raw_api_key = f"secret-key-{uuid.uuid4().hex}"

    async with redis_client_context(settings.redis_url) as client:
        service = RedisService(client=client, rate_limit_per_minute=3)
        matching_keys: list[str] = []
        try:
            results = [await service.check_rate_limit(raw_api_key) for _ in range(4)]
            assert results == [True, True, True, False]

            hashed_prefix = RedisService._hash_api_key(raw_api_key)
            matching_keys = await client.keys(f"rate:{hashed_prefix}:*")
            assert len(matching_keys) == 1
            assert raw_api_key not in matching_keys[0]

            ttl = await client.ttl(matching_keys[0])
            assert 1 <= ttl <= 60
        finally:
            if matching_keys:
                await client.delete(*matching_keys)
