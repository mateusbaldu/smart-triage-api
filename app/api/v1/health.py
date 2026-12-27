import asyncio
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import check_database_connection, get_db
from app.dependencies import get_redis_service
from app.services.redis_service import RedisService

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


@router.get("/health", response_model=HealthResponse)
async def health_check(
    response: Response,
    db: Annotated[AsyncSession, Depends(get_db)],
    redis_service: Annotated[RedisService, Depends(get_redis_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Verify real connectivity to PostgreSQL and Redis dependencies."""
    postgres_ok, redis_ok = await asyncio.gather(
        check_database_connection(db),
        redis_service.ping(),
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
