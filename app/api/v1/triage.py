import asyncio
import logging
import time
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import get_db
from app.dependencies import (
    enforce_rate_limit,
    get_alert_provider_factory,
    get_llm_provider_factory,
    get_redis_service,
    get_s3_audit_service_factory,
    require_idempotency_key,
)
from app.models.ticket import Ticket
from app.schemas.ticket import (
    LLMClassification,
    TicketResponse,
    TicketStatus,
    TriageRequest,
)
from app.services.llm_service import (
    BaseLLMProvider,
    LLMServiceError,
    build_manual_triage_classification,
)
from app.services.redis_service import IdempotencyClaim, RedisService
from app.services.s3_service import S3AuditService
from app.services.webhook_service import (
    AlertPayload,
    BaseAlertProvider,
    should_trigger_alert,
)

router = APIRouter(prefix="/api/v1", tags=["Triage"])

LLM_UNAVAILABLE_RETRY_AFTER_SECONDS = "15"
IDEMPOTENCY_HIT_HEADER = "X-Idempotency-Hit"

logger = logging.getLogger(__name__)


def _build_audit_payload(
    ticket: Ticket,
    classification: LLMClassification,
) -> dict[str, Any]:
    return {
        "ticket_id": str(ticket.id),
        "idempotency_key": ticket.idempotency_key,
        "status": str(ticket.status),
        "source": ticket.source,
        "sender": ticket.sender,
        "subject": ticket.subject,
        "message": ticket.message,
        "metadata": ticket.ticket_metadata,
        "classification": classification.model_dump(mode="json"),
        "llm_model": ticket.llm_model,
        "llm_latency_ms": ticket.llm_latency_ms,
        "created_at": ticket.created_at.isoformat(),
    }


async def _classify_with_fallback(
    payload: TriageRequest,
    llm_provider_factory: Callable[[], BaseLLMProvider],
    settings: Settings,
    claim: IdempotencyClaim,
) -> tuple[TicketStatus, LLMClassification, str, int]:
    started_at = time.perf_counter()
    try:
        provider = llm_provider_factory()
        result = await provider.classify(payload)
        return (
            TicketStatus.CLASSIFIED,
            result.classification,
            result.llm_model,
            result.latency_ms,
        )
    except LLMServiceError as exc:
        if settings.llm_fallback_mode == "manual_triage":
            logger.warning(
                "LLM classification failed; routing ticket for manual triage: %s",
                exc,
            )
            elapsed_ms = max(0, int((time.perf_counter() - started_at) * 1000))
            fallback_model = "mock" if settings.llm_provider == "mock" else settings.llm_model
            return (
                TicketStatus.PENDING_MANUAL_TRIAGE,
                build_manual_triage_classification(),
                fallback_model,
                elapsed_ms,
            )

        logger.warning("LLM classification failed in error fallback mode: %s", exc)
        await claim.release()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM classification service is temporarily unavailable",
            headers={"Retry-After": LLM_UNAVAILABLE_RETRY_AFTER_SECONDS},
        ) from exc


async def _upload_audit_safely(
    ticket: Ticket,
    classification: LLMClassification,
    s3_service_factory: Callable[[], S3AuditService],
) -> str | None:
    try:
        s3_service = s3_service_factory()
        return await s3_service.upload_audit_payload(
            ticket.id,
            _build_audit_payload(ticket, classification),
            timestamp=ticket.created_at,
        )
    except Exception as exc:
        logger.warning(
            "Unexpected S3 audit upload failure for ticket %s: %s",
            ticket.id,
            exc,
        )
        return None


async def _send_alert_safely(
    ticket: Ticket,
    classification: LLMClassification,
    alert_provider_factory: Callable[[], BaseAlertProvider],
) -> bool:
    if not should_trigger_alert(classification.urgency):
        return False

    alert_payload = AlertPayload(
        ticket_id=ticket.id,
        source=ticket.source,
        sender=ticket.sender,
        subject=ticket.subject,
        classification=classification,
        status=ticket.status,
        metadata=ticket.ticket_metadata,
    )
    try:
        alert_provider = alert_provider_factory()
        return await alert_provider.send_alert(alert_payload)
    except Exception as exc:
        logger.warning(
            "Unexpected alert webhook failure for ticket %s: %s",
            ticket.id,
            exc,
        )
        return False


async def _recover_existing_ticket(
    db: AsyncSession,
    idempotency_key: str,
    claim: IdempotencyClaim,
    response: Response,
) -> TicketResponse | None:
    result = await db.execute(select(Ticket).where(Ticket.idempotency_key == idempotency_key))
    existing = result.scalar_one_or_none()
    if existing is None:
        return None

    ticket_response = TicketResponse.from_orm_model(existing)
    await claim.complete(ticket_response.model_dump_json())
    response.status_code = status.HTTP_200_OK
    response.headers[IDEMPOTENCY_HIT_HEADER] = "true"
    return ticket_response


@router.post(
    "/triage",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_rate_limit)],
)
async def triage_ticket(
    payload: TriageRequest,
    response: Response,
    idempotency_key: Annotated[str, Depends(require_idempotency_key)],
    db: Annotated[AsyncSession, Depends(get_db)],
    redis_service: Annotated[RedisService, Depends(get_redis_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    llm_provider_factory: Annotated[
        Callable[[], BaseLLMProvider],
        Depends(get_llm_provider_factory),
    ],
    s3_service_factory: Annotated[
        Callable[[], S3AuditService],
        Depends(get_s3_audit_service_factory),
    ],
    alert_provider_factory: Annotated[
        Callable[[], BaseAlertProvider],
        Depends(get_alert_provider_factory),
    ],
) -> TicketResponse:
    """Ingest, classify, persist, audit, and alert on an incoming B2B ticket."""
    async with redis_service.claim_idempotency(idempotency_key) as claim:
        if claim.is_in_progress:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Request with this Idempotency-Key is already being processed",
            )

        if claim.is_cached and claim.cached_payload is not None:
            cached_response = TicketResponse.model_validate_json(claim.cached_payload)
            response.status_code = status.HTTP_200_OK
            response.headers[IDEMPOTENCY_HIT_HEADER] = "true"
            return cached_response

        ticket_status, classification, llm_model, llm_latency_ms = await _classify_with_fallback(
            payload=payload,
            llm_provider_factory=llm_provider_factory,
            settings=settings,
            claim=claim,
        )

        ticket = Ticket(
            idempotency_key=idempotency_key,
            status=ticket_status,
            source=payload.source,
            sender=payload.sender,
            subject=payload.subject,
            message=payload.message,
            ticket_metadata=payload.metadata,
            category=classification.category,
            urgency=classification.urgency,
            sentiment=classification.sentiment,
            summary=classification.summary,
            suggested_team=classification.suggested_team,
            confidence_score=classification.confidence_score,
            action_items=classification.action_items,
            llm_model=llm_model,
            llm_latency_ms=llm_latency_ms,
            webhook_delivered=False,
            s3_audit_key=None,
        )

        db.add(ticket)
        try:
            await db.flush()
            await db.refresh(ticket)
            await db.commit()
        except IntegrityError:
            await db.rollback()
            recovered = await _recover_existing_ticket(db, idempotency_key, claim, response)
            if recovered is not None:
                return recovered
            raise

        s3_audit_key, webhook_delivered = await asyncio.gather(
            _upload_audit_safely(ticket, classification, s3_service_factory),
            _send_alert_safely(ticket, classification, alert_provider_factory),
        )

        ticket.s3_audit_key = s3_audit_key
        ticket.webhook_delivered = webhook_delivered
        await db.commit()

        ticket_response = TicketResponse.from_orm_model(ticket)
        await claim.complete(ticket_response.model_dump_json())
        return ticket_response
