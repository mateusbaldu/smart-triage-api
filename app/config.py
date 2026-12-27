from functools import lru_cache
from typing import Literal, Self
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOCAL_S3_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1", "minio"})
DEV_S3_CREDENTIALS = frozenset({"minioadmin"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["development", "test", "staging", "production"] = "development"
    app_name: str = "SmartTriage API"
    app_version: str = "0.1.0"

    api_key: str = "dev-secret-api-key"
    rate_limit_per_minute: int = Field(default=30, gt=0)

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5433/smart_triage"
    db_use_null_pool: bool = False

    redis_url: str = "redis://localhost:6379/0"

    llm_provider: Literal["gemini", "openai_compatible", "anthropic", "mock"] = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_timeout_seconds: float = Field(default=15.0, gt=0.0)
    llm_max_retries: int = Field(default=1, ge=0, le=5)
    llm_fallback_mode: Literal["error", "manual_triage"] = "error"

    s3_bucket_name: str = "smart-triage-audit"
    s3_endpoint_url: str = ""
    s3_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""

    alert_provider: Literal["slack", "discord", "telegram"] = "slack"
    alert_webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    @model_validator(mode="after")
    def validate_s3_settings(self) -> Self:
        if not self.s3_bucket_name.strip():
            raise ValueError("S3_BUCKET_NAME must not be empty.")

        access_key = self.aws_access_key_id.strip()
        secret_key = self.aws_secret_access_key.strip()
        if bool(access_key) != bool(secret_key):
            raise ValueError(
                "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must both be set or both be empty."
            )

        if self.environment == "production":
            endpoint_url = self.s3_endpoint_url.strip()
            if endpoint_url:
                parsed = urlparse(endpoint_url)
                hostname = (parsed.hostname or "").lower()
                if hostname in LOCAL_S3_HOSTS or hostname.endswith(".local"):
                    raise ValueError(
                        "S3_ENDPOINT_URL cannot point to a local or MinIO host in production."
                    )
                if parsed.scheme != "https":
                    raise ValueError("S3_ENDPOINT_URL must use https in production.")

            if access_key.lower() in DEV_S3_CREDENTIALS or secret_key.lower() in DEV_S3_CREDENTIALS:
                raise ValueError("Development S3 credentials cannot be used in production.")

        return self

    @property
    def use_null_pool(self) -> bool:
        return self.db_use_null_pool or self.environment in {"production", "test"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
