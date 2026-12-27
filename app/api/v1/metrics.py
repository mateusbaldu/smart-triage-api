from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy import Row, Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.dependencies import enforce_rate_limit
from app.models.ticket import Ticket
from app.schemas.ticket import MetricsResponse, TicketCategory, TicketUrgency
from app.services.webhook_service import ALERT_ELIGIBLE_URGENCIES

router = APIRouter(prefix="/api/v1", tags=["Metrics"])

ELIGIBLE_ALERT_URGENCIES = tuple(sorted(ALERT_ELIGIBLE_URGENCIES))


def build_metrics_summary_query() -> Select[int, Any, int, int]:
    return select(
        func.count(Ticket.id).label("total_tickets"),
        func.avg(Ticket.llm_latency_ms).label("avg_llm_latency_ms"),
        func.count(Ticket.id)
        .filter(Ticket.urgency.in_(ELIGIBLE_ALERT_URGENCIES))
        .label("eligible_alert_tickets"),
        func.count(Ticket.id)
        .filter(
            Ticket.urgency.in_(ELIGIBLE_ALERT_URGENCIES),
            Ticket.webhook_delivered.is_(True),
        )
        .label("delivered_alert_tickets"),
    )


def build_urgency_breakdown_query() -> Select[TicketUrgency, int]:
    return select(Ticket.urgency, func.count(Ticket.id)).group_by(Ticket.urgency)


def build_category_breakdown_query() -> Select[TicketCategory, int]:
    return select(Ticket.category, func.count(Ticket.id)).group_by(Ticket.category)


def compute_avg_latency_ms(raw_avg: Decimal | float | int | None) -> float:
    if raw_avg is None:
        return 0.0
    return round(max(0.0, float(raw_avg)), 2)


def compute_webhook_delivery_rate(delivered_eligible: int, total_eligible: int) -> float:
    if total_eligible <= 0:
        return 0.0
    return round(min(1.0, max(0.0, delivered_eligible / total_eligible)), 4)


def build_group_counts(
    rows: Sequence[Row[TicketUrgency, int] | Row[TicketCategory, int] | tuple[StrEnum | str, int]],
) -> dict[str, int]:
    return {str(key): int(count) for key, count in rows}


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_metrics(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MetricsResponse:
    """Return aggregated ticket analytics and alert delivery metrics."""
    summary_row = (await db.execute(build_metrics_summary_query())).one()
    urgency_rows = (await db.execute(build_urgency_breakdown_query())).all()
    category_rows = (await db.execute(build_category_breakdown_query())).all()

    return MetricsResponse(
        total_tickets=int(summary_row.total_tickets),
        by_urgency=build_group_counts(urgency_rows),
        by_category=build_group_counts(category_rows),
        avg_llm_latency_ms=compute_avg_latency_ms(summary_row.avg_llm_latency_ms),
        webhook_delivery_rate=compute_webhook_delivery_rate(
            int(summary_row.delivered_alert_tickets),
            int(summary_row.eligible_alert_tickets),
        ),
    )
