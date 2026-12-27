import secrets
from collections.abc import AsyncGenerator, Callable
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings
from app.services.llm_service import BaseLLMProvider, get_llm_provider
from app.services.redis_service import (
    RATE_LIMIT_WINDOW_SECONDS,
    RedisService,
    redis_client_context,
)
from app.services.s3_service import S3AuditService, get_s3_audit_service
from app.services.webhook_service import BaseAlertProvider, get_alert_provider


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


def require_idempotency_key(
    idempotency_key: Annotated[
        str,
        Header(alias="Idempotency-Key", min_length=1, max_length=255),
    ],
) -> str:
    cleaned = idempotency_key.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in idempotency_key):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or blank Idempotency-Key header",
        )
    return cleaned


def get_llm_provider_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Callable[[], BaseLLMProvider]:
    def factory() -> BaseLLMProvider:
        return get_llm_provider(settings)

    return factory


def get_s3_audit_service_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Callable[[], S3AuditService]:
    def factory() -> S3AuditService:
        return get_s3_audit_service(settings)

    return factory


def get_alert_provider_factory(
    settings: Annotated[Settings, Depends(get_settings)],
) -> Callable[[], BaseAlertProvider]:
    def factory() -> BaseAlertProvider:
        return get_alert_provider(settings)

    return factory
