import asyncio
import json
import uuid
from datetime import UTC, datetime

from app.config import Settings
from app.services.s3_service import S3AuditService, build_partition_prefix, create_s3_client


def _build_minio_settings(bucket_name: str | None = None) -> Settings:
    configured = Settings()
    return configured.model_copy(
        update={
            "environment": "test",
            "s3_bucket_name": bucket_name or configured.s3_bucket_name,
            "s3_endpoint_url": configured.s3_endpoint_url or "http://localhost:9000",
            "aws_access_key_id": configured.aws_access_key_id or "minioadmin",
            "aws_secret_access_key": configured.aws_secret_access_key or "minioadmin",
        }
    )


async def test_upload_and_retrieve_audit_payload_against_real_minio() -> None:
    settings = _build_minio_settings()
    client = create_s3_client(settings)
    service = S3AuditService(bucket_name=settings.s3_bucket_name, client=client)
    ticket_id = uuid.uuid4()
    timestamp = datetime(2026, 12, 27, 15, 30, 0, tzinfo=UTC)
    payload = {
        "ticket_id": str(ticket_id),
        "source": "support_form",
        "sender": "carlos.silva@empresa-cliente.com.br",
        "subject": "Sistema de faturamento fora do ar após atualização",
        "message": "Não conseguimos emitir notas fiscais desde as 09h.",
        "metadata": {"company_id": "comp_98765", "plan": "enterprise"},
    }

    key = await service.upload_audit_payload(ticket_id, payload, timestamp=timestamp)
    assert key == f"{build_partition_prefix(ticket_id)}/audit/2026/12/27/{ticket_id}.json"

    try:
        stored_payload = await service.get_audit_payload(key)
        assert stored_payload == payload

        raw_response = await asyncio.to_thread(
            client.get_object,
            Bucket=settings.s3_bucket_name,
            Key=key,
        )
        assert raw_response["ContentType"] == "application/json; charset=utf-8"
        raw_body = await asyncio.to_thread(raw_response["Body"].read)
        assert json.loads(raw_body.decode("utf-8")) == payload
    finally:
        await service.delete_audit_payload(key)


async def test_upload_audit_payload_to_nonexistent_bucket_degrades_gracefully() -> None:
    missing_bucket = f"nonexistent-bucket-{uuid.uuid4().hex}"
    settings = _build_minio_settings(bucket_name=missing_bucket)
    client = create_s3_client(settings)
    service = S3AuditService(bucket_name=missing_bucket, client=client)

    result = await service.upload_audit_payload(
        uuid.uuid4(),
        {"event": "graceful-degradation-check"},
    )

    assert result is None
