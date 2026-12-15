from datetime import timedelta
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.outbox import OutboxEvent


class OutboxRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def create(self, event: OutboxEvent) -> OutboxEvent:
        self.db.add(event)
        await self.db.flush()
        return event

    async def get_pending_events_for_update(
        self,
        batch_size: int = 100,
    ) -> list[OutboxEvent]:
        statement = (
            select(OutboxEvent)
            .where(
                OutboxEvent.published_at.is_(None),
                OutboxEvent.available_at <= func.now(),
                or_(
                    OutboxEvent.lease_expires_at.is_(None),
                    OutboxEvent.lease_expires_at <= func.now(),
                ),
            )
            .order_by(OutboxEvent.available_at, OutboxEvent.id)
            .limit(batch_size)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )

        result = await self.db.execute(statement)
        return list(result.scalars().all())

    async def claim_next(
        self, publisher_id: str, lease_seconds: int
    ) -> OutboxEvent | None:
        events = await self.get_pending_events_for_update(batch_size=1)
        if not events:
            return None

        event = events[0]
        event.publisher_id = publisher_id
        event.publication_token = uuid4()
        event.lease_expires_at = func.clock_timestamp() + timedelta(
            seconds=lease_seconds
        )
        event.attempt_count += 1
        await self.db.flush()
        return event

    async def finalize(
        self,
        event_id: UUID,
        token: UUID,
        *,
        error: str | None = None,
        retry_delay: int = 0,
    ) -> bool:
        statement = (
            update(OutboxEvent)
            .where(
                OutboxEvent.id == event_id,
                OutboxEvent.publication_token == token,
                OutboxEvent.published_at.is_(None),
                OutboxEvent.lease_expires_at > func.clock_timestamp(),
            )
            .values(
                publisher_id=None,
                publication_token=None,
                lease_expires_at=None,
                last_error=error,
            )
            .returning(OutboxEvent.id)
        )
        if error is None:
            statement = statement.values(published_at=func.clock_timestamp())
        else:
            statement = statement.values(
                available_at=func.clock_timestamp() + timedelta(seconds=retry_delay)
            )
        return (await self.db.scalar(statement)) is not None
