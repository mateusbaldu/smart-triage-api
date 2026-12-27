import asyncio
import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import boto3
from botocore.config import Config

from app.config import Settings, get_settings

AUDIT_KEY_PREFIX = "audit"
AUDIT_PARTITION_PREFIX_LENGTH = 4
DEFAULT_S3_CONNECT_TIMEOUT_SECONDS = 3.0
DEFAULT_S3_READ_TIMEOUT_SECONDS = 3.0
DEFAULT_S3_MAX_ATTEMPTS = 3

logger = logging.getLogger(__name__)


def build_partition_prefix(ticket_id: UUID | str) -> str:
    return hashlib.sha256(str(ticket_id).encode("utf-8")).hexdigest()[
        :AUDIT_PARTITION_PREFIX_LENGTH
    ]


def build_audit_key(ticket_id: UUID | str, timestamp: datetime | None = None) -> str:
    if timestamp is None:
        utc_time = datetime.now(UTC)
    elif timestamp.tzinfo is None:
        utc_time = timestamp.replace(tzinfo=UTC)
    else:
        utc_time = timestamp.astimezone(UTC)

    partition_prefix = build_partition_prefix(ticket_id)
    return f"{partition_prefix}/{AUDIT_KEY_PREFIX}/{utc_time:%Y/%m/%d}/{ticket_id}.json"


def serialize_audit_payload(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")


def create_s3_client(
    settings: Settings,
    *,
    connect_timeout: float = DEFAULT_S3_CONNECT_TIMEOUT_SECONDS,
    read_timeout: float = DEFAULT_S3_READ_TIMEOUT_SECONDS,
    max_attempts: int = DEFAULT_S3_MAX_ATTEMPTS,
) -> Any:
    endpoint_url = settings.s3_endpoint_url.strip()
    access_key = settings.aws_access_key_id.strip()
    secret_key = settings.aws_secret_access_key.strip()

    client_config = Config(
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        retries={"max_attempts": max_attempts, "mode": "standard"},
        s3={"addressing_style": "path"} if endpoint_url else None,
    )

    client_kwargs: dict[str, Any] = {
        "region_name": settings.s3_region,
        "config": client_config,
    }
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url
    if access_key and secret_key:
        client_kwargs["aws_access_key_id"] = access_key
        client_kwargs["aws_secret_access_key"] = secret_key

    return boto3.client("s3", **client_kwargs)


class S3AuditService:
    def __init__(self, bucket_name: str, client: Any) -> None:
        self._bucket_name = bucket_name
        self._client = client

    @property
    def bucket_name(self) -> str:
        return self._bucket_name

    def _put_json_object(self, key: str, body: bytes) -> None:
        self._client.put_object(
            Bucket=self._bucket_name,
            Key=key,
            Body=body,
            ContentType="application/json; charset=utf-8",
        )

    def _get_json_object(self, key: str) -> dict[str, Any]:
        response = self._client.get_object(Bucket=self._bucket_name, Key=key)
        raw_content = response["Body"].read().decode("utf-8")
        return json.loads(raw_content)

    async def upload_audit_payload(
        self,
        ticket_id: UUID | str,
        payload: dict[str, Any],
        *,
        timestamp: datetime | None = None,
    ) -> str | None:
        key = build_audit_key(ticket_id, timestamp=timestamp)
        try:
            body = serialize_audit_payload(payload)
            await asyncio.to_thread(self._put_json_object, key, body)
        except Exception as exc:
            logger.warning(
                "Failed to upload audit payload for ticket %s to s3://%s/%s: %s",
                ticket_id,
                self._bucket_name,
                key,
                exc,
            )
            return None
        return key

    async def get_audit_payload(self, key: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_json_object, key)

    async def delete_audit_payload(self, key: str) -> None:
        await asyncio.to_thread(
            self._client.delete_object,
            Bucket=self._bucket_name,
            Key=key,
        )


def get_s3_audit_service(settings: Settings | None = None) -> S3AuditService:
    active_settings = settings or get_settings()
    return S3AuditService(
        bucket_name=active_settings.s3_bucket_name,
        client=create_s3_client(active_settings),
    )
