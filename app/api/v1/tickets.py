from collections.abc import Sequence
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy import ColumnElement, Select, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.dependencies import enforce_rate_limit
from app.models.ticket import Ticket
from app.schemas.ticket import (
    TicketCategory,
    TicketListResponse,
    TicketResponse,
    TicketStatus,
    TicketUrgency,
)

router = APIRouter(prefix="/api/v1", tags=["Tickets"])

DEFAULT_TICKETS_LIMIT = 20
MAX_TICKETS_LIMIT = 100
MAX_TICKETS_OFFSET = 100_000


def build_ticket_filters(
    *,
    urgency: TicketUrgency | None = None,
    category: TicketCategory | None = None,
    status: TicketStatus | None = None,
) -> list[ColumnElement[bool]]:
    filters: list[ColumnElement[bool]] = []
    if urgency is not None:
        filters.append(Ticket.urgency == urgency)
    if category is not None:
        filters.append(Ticket.category == category)
    if status is not None:
        filters.append(Ticket.status == status)
    return filters


def build_tickets_count_query(filters: Sequence[ColumnElement[bool]]) -> Select[int]:
    return select(func.count(Ticket.id)).where(*filters)


def build_tickets_list_query(
    filters: Sequence[ColumnElement[bool]],
    *,
    limit: int,
    offset: int,
) -> Select[Ticket, int]:
    return (
        select(Ticket, func.count(Ticket.id).over().label("total_count"))
        .where(*filters)
        .order_by(Ticket.created_at.desc(), Ticket.id.desc())
        .limit(limit)
        .offset(offset)
    )


@router.get(
    "/tickets",
    response_model=TicketListResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def list_tickets(
    db: Annotated[AsyncSession, Depends(get_db)],
    urgency: Annotated[
        TicketUrgency | None,
        Query(description="Filter tickets by urgency level."),
    ] = None,
    category: Annotated[
        TicketCategory | None,
        Query(description="Filter tickets by business category."),
    ] = None,
    status: Annotated[
        TicketStatus | None,
        Query(description="Filter tickets by processing status."),
    ] = None,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=MAX_TICKETS_LIMIT,
            description="Maximum number of tickets to return.",
        ),
    ] = DEFAULT_TICKETS_LIMIT,
    offset: Annotated[
        int,
        Query(
            ge=0,
            le=MAX_TICKETS_OFFSET,
            description="Number of tickets to skip.",
        ),
    ] = 0,
) -> TicketListResponse:
    """List persisted tickets with optional filtering and pagination."""
    filters = build_ticket_filters(urgency=urgency, category=category, status=status)
    list_stmt = build_tickets_list_query(filters, limit=limit, offset=offset)

    rows = (await db.execute(list_stmt)).all()
    if rows:
        items = [TicketResponse.from_orm_model(ticket) for ticket, _ in rows]
        total = int(rows[0][1])
    else:
        items = []
        total = (
            0
            if offset == 0
            else int((await db.execute(build_tickets_count_query(filters))).scalar_one())
        )

    return TicketListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )
