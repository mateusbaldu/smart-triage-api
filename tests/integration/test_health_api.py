from collections.abc import AsyncGenerator

from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.database import create_db_engine, get_db
from app.main import app


async def test_health_endpoint_with_real_services(async_client: AsyncClient) -> None:
    test_settings = Settings(_env_file=None, environment="test")
    test_engine = create_db_engine(test_settings)
    session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async def override_get_db() -> AsyncGenerator[AsyncSession, None]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    try:
        response = await async_client.get("/health")
    finally:
        app.dependency_overrides.clear()
        await test_engine.dispose()

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["services"] == {
        "api": "up",
        "postgres": "up",
        "redis": "up",
    }
