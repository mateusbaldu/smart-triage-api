import io
import json
import logging
import re
from datetime import UTC, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError

from app.config import Settings
from app.services.s3_service import (
    DEFAULT_S3_CONNECT_TIMEOUT_SECONDS,
    DEFAULT_S3_MAX_ATTEMPTS,
    DEFAULT_S3_READ_TIMEOUT_SECONDS,
    S3AuditService,
    build_audit_key,
    build_partition_prefix,
    create_s3_client,
    get_s3_audit_service,
    serialize_audit_payload,
)


def test_build_partition_prefix_is_deterministic_four_char_hex() -> None:
    first = build_partition_prefix("ticket-alpha")
    second = build_partition_prefix("ticket-alpha")
    other = build_partition_prefix("ticket-beta")

    assert re.fullmatch(r"[0-9a-f]{4}", first)
    assert first == second
    assert first != other


def test_build_audit_key_converts_aware_timestamp_to_utc() -> None:
    ticket_id = uuid4()
    local_tz = timezone(timedelta(hours=-3))
    timestamp = datetime(2026, 12, 31, 22, 30, 0, tzinfo=local_tz)
    expected_prefix = build_partition_prefix(ticket_id)

    key = build_audit_key(ticket_id, timestamp=timestamp)

    assert key == f"{expected_prefix}/audit/2027/01/01/{ticket_id}.json"


def test_build_audit_key_treats_naive_timestamp_as_utc() -> None:
    timestamp = datetime(2026, 11, 21, 14, 0, 0)
    expected_prefix = build_partition_prefix("ticket-123")

    key = build_audit_key("ticket-123", timestamp=timestamp)

    assert key == f"{expected_prefix}/audit/2026/11/21/ticket-123.json"


def test_build_audit_key_defaults_to_current_utc_date() -> None:
    key = build_audit_key("ticket-now")

    assert re.fullmatch(r"[0-9a-f]{4}/audit/\d{4}/\d{2}/\d{2}/ticket-now\.json", key)


def test_serialize_audit_payload_handles_utf8_uuid_datetime_and_sorts_keys() -> None:
    ticket_id = uuid4()
    created_at = datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC)
    payload = {
        "subject": "Cobrança duplicada na emissão de NF-e",
        "id": ticket_id,
        "created_at": created_at,
    }

    encoded = serialize_audit_payload(payload)
    decoded_text = encoded.decode("utf-8")
    parsed = json.loads(decoded_text)

    assert "Cobrança duplicada" in decoded_text
    assert list(parsed.keys()) == ["created_at", "id", "subject"]
    assert parsed["id"] == str(ticket_id)
    assert parsed["created_at"] == str(created_at)


def test_create_s3_client_configures_minio_endpoint_and_credentials() -> None:
    settings = Settings(
        _env_file=None,
        environment="development",
        s3_endpoint_url="http://localhost:9000",
        s3_region="us-east-1",
        aws_access_key_id="minioadmin",
        aws_secret_access_key="minioadmin",
    )

    with patch("app.services.s3_service.boto3.client") as mock_boto_client:
        create_s3_client(settings)

    mock_boto_client.assert_called_once()
    service_name = mock_boto_client.call_args.args[0]
    kwargs = mock_boto_client.call_args.kwargs
    config = kwargs["config"]

    assert service_name == "s3"
    assert kwargs["endpoint_url"] == "http://localhost:9000"
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["aws_access_key_id"] == "minioadmin"
    assert kwargs["aws_secret_access_key"] == "minioadmin"
    assert config.connect_timeout == DEFAULT_S3_CONNECT_TIMEOUT_SECONDS
    assert config.read_timeout == DEFAULT_S3_READ_TIMEOUT_SECONDS
    assert config.retries == {"max_attempts": DEFAULT_S3_MAX_ATTEMPTS, "mode": "standard"}
    assert config.s3 == {"addressing_style": "path"}


def test_create_s3_client_uses_iam_role_defaults_when_endpoint_and_keys_are_empty() -> None:
    settings = Settings(
        _env_file=None,
        environment="production",
        s3_region="sa-east-1",
        s3_endpoint_url="",
        aws_access_key_id="",
        aws_secret_access_key="",
    )

    with patch("app.services.s3_service.boto3.client") as mock_boto_client:
        create_s3_client(settings)

    kwargs = mock_boto_client.call_args.kwargs
    config = kwargs["config"]

    assert "endpoint_url" not in kwargs
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs
    assert kwargs["region_name"] == "sa-east-1"
    assert config.s3 is None


async def test_upload_audit_payload_returns_key_and_writes_json_object() -> None:
    mock_client = MagicMock()
    service = S3AuditService(bucket_name="smart-triage-audit", client=mock_client)
    timestamp = datetime(2026, 12, 27, 12, 0, 0, tzinfo=UTC)
    payload = {"ticket_id": "t-1", "message": "Falha crítica no faturamento"}
    expected_key = f"{build_partition_prefix('t-1')}/audit/2026/12/27/t-1.json"

    key = await service.upload_audit_payload("t-1", payload, timestamp=timestamp)

    assert service.bucket_name == "smart-triage-audit"
    assert key == expected_key
    mock_client.put_object.assert_called_once_with(
        Bucket="smart-triage-audit",
        Key=expected_key,
        Body=serialize_audit_payload(payload),
        ContentType="application/json; charset=utf-8",
    )


async def test_upload_audit_payload_returns_none_and_logs_on_client_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_client = MagicMock()
    mock_client.put_object.side_effect = ClientError(
        error_response={"Error": {"Code": "NoSuchBucket", "Message": "Bucket missing"}},
        operation_name="PutObject",
    )
    service = S3AuditService(bucket_name="missing-bucket", client=mock_client)

    with caplog.at_level(logging.WARNING):
        key = await service.upload_audit_payload("t-err", {"ok": False})

    assert key is None
    assert "Failed to upload audit payload for ticket t-err" in caplog.text
    assert "missing-bucket" in caplog.text


async def test_upload_audit_payload_returns_none_and_logs_on_unexpected_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_client = MagicMock()
    mock_client.put_object.side_effect = RuntimeError("network timeout")
    service = S3AuditService(bucket_name="smart-triage-audit", client=mock_client)

    with caplog.at_level(logging.WARNING):
        key = await service.upload_audit_payload("t-boom", {"ok": False})

    assert key is None
    assert "network timeout" in caplog.text


async def test_get_and_delete_audit_payload_delegate_to_boto3_client() -> None:
    expected_payload = {"ticket_id": "t-42", "status": "CLASSIFIED"}
    mock_client = MagicMock()
    mock_client.get_object.return_value = {
        "Body": io.BytesIO(json.dumps(expected_payload).encode("utf-8"))
    }
    service = S3AuditService(bucket_name="smart-triage-audit", client=mock_client)

    result = await service.get_audit_payload("audit/2026/12/27/t-42.json")
    await service.delete_audit_payload("audit/2026/12/27/t-42.json")

    assert result == expected_payload
    mock_client.get_object.assert_called_once_with(
        Bucket="smart-triage-audit",
        Key="audit/2026/12/27/t-42.json",
    )
    mock_client.delete_object.assert_called_once_with(
        Bucket="smart-triage-audit",
        Key="audit/2026/12/27/t-42.json",
    )


def test_get_s3_audit_service_uses_explicit_or_default_settings() -> None:
    explicit_settings = Settings(_env_file=None, s3_bucket_name="custom-audit-bucket")
    default_settings = Settings(_env_file=None, s3_bucket_name="default-audit-bucket")
    mock_client = MagicMock()

    with patch(
        "app.services.s3_service.create_s3_client", return_value=mock_client
    ) as mock_factory:
        explicit_service = get_s3_audit_service(explicit_settings)

    assert explicit_service.bucket_name == "custom-audit-bucket"
    mock_factory.assert_called_once_with(explicit_settings)

    with (
        patch("app.services.s3_service.get_settings", return_value=default_settings),
        patch("app.services.s3_service.create_s3_client", return_value=mock_client) as mock_factory,
    ):
        default_service = get_s3_audit_service()

    assert default_service.bucket_name == "default-audit-bucket"
    mock_factory.assert_called_once_with(default_settings)
