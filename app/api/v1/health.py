import asyncio
from typing import Annotated, Literal

import redis.asyncio as redis
from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import check_database_connection, get_db

router = APIRouter(tags=["Health"])

ServiceState = Literal["up", "down"]


class ServicesHealth(BaseModel):
    api: ServiceState = Field(description="Operational status of the FastAPI application.")
    postgres: ServiceState = Field(description="Connectivity status of PostgreSQL.")
    redis: ServiceState = Field(description="Connectivity status of Redis.")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = Field(description="Overall health status of the service.")
    environment: str = Field(description="Active deployment environment.")
    services: ServicesHealth = Field(description="Health status of each dependency.")


async def check_redis_connection(redis_url: str) -> bool:
    client = redis.from_url(redis_url, socket_connect_timeout=2.0, socket_timeout=2.0)
    try:
        return bool(await client.ping())
    except Exception:
        return False
    finally:
        await client.aclose()


@router.get("/health", response_model=HealthResponse)
async def health_check(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Verify real connectivity to PostgreSQL and Redis dependencies."""
    postgres_ok, redis_ok = await asyncio.gather(
        check_database_connection(db),
        check_redis_connection(settings.redis_url),
    )

    all_healthy = postgres_ok and redis_ok
    if not all_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if all_healthy else "degraded",
        environment=settings.environment,
        services=ServicesHealth(
            api="up",
            postgres="up" if postgres_ok else "down",
            redis="up" if redis_ok else "down",
        ),
    )
