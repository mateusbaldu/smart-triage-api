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
) -> Select[Ticket]:
    return (
        select(Ticket)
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
            description="Number of tickets to skip.",
        ),
    ] = 0,
) -> TicketListResponse:
    """List persisted tickets with optional filtering and pagination."""
    filters = build_ticket_filters(urgency=urgency, category=category, status=status)
    count_stmt = build_tickets_count_query(filters)
    list_stmt = build_tickets_list_query(filters, limit=limit, offset=offset)

    total = int((await db.execute(count_stmt)).scalar_one())
    tickets = (await db.execute(list_stmt)).scalars().all()

    return TicketListResponse(
        items=[TicketResponse.from_orm_model(ticket) for ticket in tickets],
        total=total,
        limit=limit,
        offset=offset,
    )
