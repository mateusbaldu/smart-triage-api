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


def test_settings_rejects_empty_s3_bucket_name() -> None:
    with pytest.raises(ValidationError, match="S3_BUCKET_NAME must not be empty"):
        Settings(_env_file=None, s3_bucket_name="   ")


@pytest.mark.parametrize(
    ("access_key", "secret_key"),
    [
        ("only-access-key", ""),
        ("", "only-secret-key"),
    ],
)
def test_settings_rejects_partial_aws_credentials(access_key: str, secret_key: str) -> None:
    with pytest.raises(
        ValidationError,
        match="AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY must both be set or both be empty",
    ):
        Settings(
            _env_file=None,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )


@pytest.mark.parametrize(
    "endpoint_url",
    [
        "http://localhost:9000",
        "https://minio:9000",
        "https://storage.local",
    ],
)
def test_settings_production_rejects_local_s3_endpoint(endpoint_url: str) -> None:
    with pytest.raises(
        ValidationError,
        match="S3_ENDPOINT_URL cannot point to a local or MinIO host in production",
    ):
        Settings(_env_file=None, environment="production", s3_endpoint_url=endpoint_url)


def test_settings_production_rejects_non_https_s3_endpoint() -> None:
    with pytest.raises(
        ValidationError,
        match="S3_ENDPOINT_URL must use https in production",
    ):
        Settings(
            _env_file=None,
            environment="production",
            s3_endpoint_url="http://s3.custom-cloud.com",
        )


@pytest.mark.parametrize(
    ("access_key", "secret_key"),
    [
        ("minioadmin", "real-secret-key"),
        ("real-access-key", "minioadmin"),
        ("MINIOADMIN", "MINIOADMIN"),
    ],
)
def test_settings_production_rejects_dev_s3_credentials(access_key: str, secret_key: str) -> None:
    with pytest.raises(
        ValidationError,
        match="Development S3 credentials cannot be used in production",
    ):
        Settings(
            _env_file=None,
            environment="production",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
        )


def test_settings_allows_valid_dev_and_production_s3_configs() -> None:
    dev_settings = Settings(
        _env_file=None,
        environment="development",
        s3_endpoint_url="http://localhost:9000",
        aws_access_key_id="minioadmin",
        aws_secret_access_key="minioadmin",
    )
    prod_iam_settings = Settings(_env_file=None, environment="production")
    prod_custom_settings = Settings(
        _env_file=None,
        environment="production",
        s3_endpoint_url="https://s3.custom-cloud.com",
        aws_access_key_id="AKIAEXAMPLEKEY",
        aws_secret_access_key="real-secret-value",
    )

    assert dev_settings.s3_endpoint_url == "http://localhost:9000"
    assert prod_iam_settings.s3_endpoint_url == ""
    assert prod_iam_settings.aws_access_key_id == ""
    assert prod_custom_settings.s3_endpoint_url == "https://s3.custom-cloud.com"
