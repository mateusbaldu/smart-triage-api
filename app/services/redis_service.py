import hashlib
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum

import redis.asyncio as redis

IDEMPOTENCY_PROCESSING_SENTINEL = "PROCESSING"
IDEMPOTENCY_LOCK_TTL_SECONDS = 60
IDEMPOTENCY_CACHE_TTL_SECONDS = 86_400
RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_REDIS_SOCKET_TIMEOUT_SECONDS = 2.0

ATOMIC_RATE_LIMIT_SCRIPT = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
return current
"""

ATOMIC_CLAIM_IDEMPOTENCY_SCRIPT = """
local acquired = redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', tonumber(ARGV[2]))
if acquired then
    return {1, ''}
end
local existing = redis.call('GET', KEYS[1])
if not existing then
    return {0, ''}
end
return {0, existing}
"""


class IdempotencyStatus(StrEnum):
    ACQUIRED = "ACQUIRED"
    IN_PROGRESS = "IN_PROGRESS"
    CACHED = "CACHED"


@dataclass
class IdempotencyClaim:
    key: str
    status: IdempotencyStatus
    cached_payload: str | None = None
    _service: "RedisService | None" = field(default=None, repr=False, compare=False)
    _completed: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def is_acquired(self) -> bool:
        return self.status is IdempotencyStatus.ACQUIRED

    @property
    def is_in_progress(self) -> bool:
        return self.status is IdempotencyStatus.IN_PROGRESS

    @property
    def is_cached(self) -> bool:
        return self.status is IdempotencyStatus.CACHED

    @property
    def is_completed(self) -> bool:
        return self._completed

    async def complete(self, payload_json: str) -> None:
        if not self.is_acquired or self._service is None:
            raise RuntimeError("Cannot complete an idempotency claim that was not acquired.")
        await self._service.save_idempotency_result(self.key, payload_json)
        self._completed = True

    async def release(self) -> None:
        if not self.is_acquired or self._completed or self._service is None:
            return
        await self._service.release_idempotency_lock(self.key)
        self._completed = True

    async def release_if_pending(self) -> None:
        if self.is_acquired and not self.is_completed:
            await self.release()


def create_redis_client(
    redis_url: str,
    *,
    socket_timeout: float = DEFAULT_REDIS_SOCKET_TIMEOUT_SECONDS,
) -> redis.Redis:
    return redis.from_url(
        redis_url,
        decode_responses=True,
        socket_connect_timeout=socket_timeout,
        socket_timeout=socket_timeout,
    )


@asynccontextmanager
async def redis_client_context(
    redis_url: str,
    *,
    socket_timeout: float = DEFAULT_REDIS_SOCKET_TIMEOUT_SECONDS,
) -> AsyncGenerator[redis.Redis, None]:
    client = create_redis_client(redis_url, socket_timeout=socket_timeout)
    try:
        yield client
    finally:
        await client.aclose()


async def check_redis_connection(redis_url: str) -> bool:
    async with redis_client_context(redis_url) as client:
        service = RedisService(client=client)
        return await service.ping()


class RedisService:
    def __init__(
        self,
        client: redis.Redis,
        *,
        rate_limit_per_minute: int = 30,
        lock_ttl_seconds: int = IDEMPOTENCY_LOCK_TTL_SECONDS,
        cache_ttl_seconds: int = IDEMPOTENCY_CACHE_TTL_SECONDS,
    ) -> None:
        self._client = client
        self._rate_limit_per_minute = rate_limit_per_minute
        self._lock_ttl_seconds = lock_ttl_seconds
        self._cache_ttl_seconds = cache_ttl_seconds

    @staticmethod
    def _hash_api_key(api_key: str) -> str:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]

    def _rate_limit_key(self, api_key: str, current_minute: int) -> str:
        return f"rate:{self._hash_api_key(api_key)}:{current_minute}"

    @staticmethod
    def _idempotency_key(key: str) -> str:
        return f"idemp:{key}"

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    async def check_rate_limit(self, api_key: str) -> bool:
        current_minute = int(time.time() // RATE_LIMIT_WINDOW_SECONDS)
        redis_key = self._rate_limit_key(api_key, current_minute)
        count = await self._client.eval(
            ATOMIC_RATE_LIMIT_SCRIPT,
            1,
            redis_key,
            str(RATE_LIMIT_WINDOW_SECONDS),
        )
        return int(count) <= self._rate_limit_per_minute

    async def acquire_idempotency_lock(self, key: str) -> tuple[bool, str | None]:
        redis_key = self._idempotency_key(key)
        acquired_flag, existing_value = await self._client.eval(
            ATOMIC_CLAIM_IDEMPOTENCY_SCRIPT,
            1,
            redis_key,
            IDEMPOTENCY_PROCESSING_SENTINEL,
            str(self._lock_ttl_seconds),
        )
        if int(acquired_flag) == 1:
            return True, None
        return False, str(existing_value) if existing_value else None

    @asynccontextmanager
    async def claim_idempotency(self, key: str) -> AsyncGenerator[IdempotencyClaim, None]:
        acquired, existing_value = await self.acquire_idempotency_lock(key)

        if acquired:
            claim = IdempotencyClaim(
                key=key,
                status=IdempotencyStatus.ACQUIRED,
                _service=self,
            )
        elif not existing_value or existing_value == IDEMPOTENCY_PROCESSING_SENTINEL:
            claim = IdempotencyClaim(
                key=key,
                status=IdempotencyStatus.IN_PROGRESS,
                _service=self,
            )
        else:
            claim = IdempotencyClaim(
                key=key,
                status=IdempotencyStatus.CACHED,
                cached_payload=existing_value,
                _service=self,
            )

        try:
            yield claim
        finally:
            await claim.release_if_pending()

    async def save_idempotency_result(self, key: str, payload_json: str) -> None:
        await self._client.set(
            self._idempotency_key(key),
            payload_json,
            ex=self._cache_ttl_seconds,
        )

    async def release_idempotency_lock(self, key: str) -> None:
        await self._client.delete(self._idempotency_key(key))
