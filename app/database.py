from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import NullPool

from app.config import Settings, get_settings


class Base(DeclarativeBase):
    pass


def create_db_engine(settings: Settings | None = None) -> AsyncEngine:
    active_settings = settings or get_settings()
    if active_settings.use_null_pool:
        return create_async_engine(
            active_settings.database_url,
            poolclass=NullPool,
        )
    return create_async_engine(
        active_settings.database_url,
        pool_pre_ping=True,
    )


engine = create_db_engine()
async_session_factory = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_factory() as session:
        yield session


async def check_database_connection(session: AsyncSession) -> bool:
    try:
        await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
