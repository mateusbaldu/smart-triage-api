import secrets
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings
from app.services.redis_service import (
    RATE_LIMIT_WINDOW_SECONDS,
    RedisService,
    redis_client_context,
)


async def get_redis_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncGenerator[RedisService, None]:
    async with redis_client_context(settings.redis_url) as client:
        yield RedisService(
            client=client,
            rate_limit_per_minute=settings.rate_limit_per_minute,
        )


def verify_api_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> str:
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return x_api_key


async def enforce_rate_limit(
    api_key: Annotated[str, Depends(verify_api_key)],
    redis_service: Annotated[RedisService, Depends(get_redis_service)],
) -> str:
    allowed = await redis_service.check_rate_limit(api_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(RATE_LIMIT_WINDOW_SECONDS)},
        )
    return api_key
