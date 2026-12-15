import asyncio
import logging
from collections.abc import Callable
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.retry import calculate_retry_delay
from app.repositories.outbox import OutboxRepository

logger = logging.getLogger(__name__)


class OutboxPublisher:
    def __init__(self, db: AsyncSession, send_task: Callable[[str], None]):
        self.db = db
        self.repository = OutboxRepository(db)
        self.send_task = send_task

    async def publish_pending(self, publisher_id: str, batch_size: int = 100) -> int:
        published = 0
        for _ in range(batch_size):
            # Claim just before sending so later events retain their full lease.
            async with self.db.begin():
                event = await self.repository.claim_next(publisher_id, lease_seconds=30)
                if event is None:
                    break
                event_id, token = event.id, event.publication_token
                event_type, payload = event.event_type, event.payload
                attempt = event.attempt_count

            error = None
            delay = 0
            try:
                if event_type != "TASK_EXECUTION_REQUESTED":
                    raise ValueError("Unsupported outbox event type")
                task_id = str(UUID(payload["task_id"]))
                await asyncio.to_thread(self.send_task, task_id)
            except Exception as exc:
                logger.exception("Publication failed for event %s", event_id)
                error = type(exc).__name__
                delay = calculate_retry_delay(min(attempt - 1, 6))

            async with self.db.begin():
                updated = await self.repository.finalize(
                    event_id, token, error=error, retry_delay=delay
                )
            if not updated:
                logger.warning("Lost publication lease for event %s", event_id)
            elif error is None:
                published += 1
        return published
