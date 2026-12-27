import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.environment == "development"
    assert settings.app_name == "SmartTriage API"
    assert settings.rate_limit_per_minute == 30
    assert settings.llm_provider == "gemini"
    assert settings.llm_max_retries == 1
    assert settings.llm_fallback_mode == "error"
    assert settings.alert_provider == "slack"
    assert settings.use_null_pool is False


def test_settings_accepts_anthropic_provider() -> None:
    settings = Settings(_env_file=None, llm_provider="anthropic", llm_max_retries=2)

    assert settings.llm_provider == "anthropic"
    assert settings.llm_max_retries == 2


def test_settings_use_null_pool_for_production_and_test() -> None:
    prod_settings = Settings(_env_file=None, environment="production")
    test_settings = Settings(_env_file=None, environment="test")
    explicit_settings = Settings(_env_file=None, environment="development", db_use_null_pool=True)

    assert prod_settings.use_null_pool is True
    assert test_settings.use_null_pool is True
    assert explicit_settings.use_null_pool is True


def test_settings_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="invalid_env")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="unknown_provider")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, rate_limit_per_minute=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_timeout_seconds=-1.0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_max_retries=-1)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_max_retries=6)


def test_get_settings_returns_cached_instance() -> None:
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()

    assert first is second
