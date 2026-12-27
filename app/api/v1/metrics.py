from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from sqlalchemy import Select, func, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.dependencies import enforce_rate_limit
from app.models.ticket import Ticket
from app.schemas.ticket import MetricsResponse, TicketCategory, TicketUrgency
from app.services.webhook_service import ALERT_ELIGIBLE_URGENCIES

router = APIRouter(prefix="/api/v1", tags=["Metrics"])

ELIGIBLE_ALERT_URGENCIES = tuple(sorted(ALERT_ELIGIBLE_URGENCIES))


def build_metrics_query() -> Select[Any, Any, TicketUrgency, TicketCategory, int, Any, int, int]:
    return select(
        func.grouping(Ticket.urgency).label("urgency_grouping"),
        func.grouping(Ticket.category).label("category_grouping"),
        Ticket.urgency,
        Ticket.category,
        func.count(Ticket.id).label("ticket_count"),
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
    ).group_by(
        func.grouping_sets(
            tuple_(),
            tuple_(Ticket.urgency),
            tuple_(Ticket.category),
        )
    )


def compute_avg_latency_ms(raw_avg: Decimal | float | int | None) -> float:
    if raw_avg is None:
        return 0.0
    return round(max(0.0, float(raw_avg)), 2)


def compute_webhook_delivery_rate(delivered_eligible: int, total_eligible: int) -> float:
    if total_eligible <= 0:
        return 0.0
    return round(min(1.0, max(0.0, delivered_eligible / total_eligible)), 4)


def build_metrics_response(rows: Sequence[Any]) -> MetricsResponse:
    total_tickets = 0
    raw_avg_latency: Decimal | float | int | None = None
    eligible_alert_tickets = 0
    delivered_alert_tickets = 0
    by_urgency: dict[str, int] = {}
    by_category: dict[str, int] = {}

    for row in rows:
        if row.urgency_grouping == 1 and row.category_grouping == 1:
            total_tickets = int(row.ticket_count)
            raw_avg_latency = row.avg_llm_latency_ms
            eligible_alert_tickets = int(row.eligible_alert_tickets)
            delivered_alert_tickets = int(row.delivered_alert_tickets)
        elif row.urgency_grouping == 0 and row.urgency is not None:
            by_urgency[str(row.urgency)] = int(row.ticket_count)
        elif row.category_grouping == 0 and row.category is not None:
            by_category[str(row.category)] = int(row.ticket_count)

    return MetricsResponse(
        total_tickets=total_tickets,
        by_urgency=by_urgency,
        by_category=by_category,
        avg_llm_latency_ms=compute_avg_latency_ms(raw_avg_latency),
        webhook_delivery_rate=compute_webhook_delivery_rate(
            delivered_alert_tickets,
            eligible_alert_tickets,
        ),
    )


@router.get(
    "/metrics",
    response_model=MetricsResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_metrics(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> MetricsResponse:
    """Return aggregated ticket analytics and alert delivery metrics."""
    rows = (await db.execute(build_metrics_query())).all()
    return build_metrics_response(rows)
