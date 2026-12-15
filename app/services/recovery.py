import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.retry import calculate_retry_delay
from app.models.outbox import OutboxEvent
from app.models.task import Task, TaskStatus
from app.repositories.outbox import OutboxRepository
from app.repositories.task import TaskRepository

logger = logging.getLogger(__name__)


class TaskRecoveryService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.task_repository = TaskRepository(db)
        self.outbox_repository = OutboxRepository(db)

    async def recover_expired_tasks(self, batch_size: int = 100) -> int:
        """Return the number of expired tasks moved to RETRYING or FAILED."""
        recovered = 0
        async with self.db.begin():
            tasks = await self.task_repository.get_expired_tasks_for_update(batch_size)
            for task in tasks:
                # A savepoint rollback expires the modified ORM object's attributes.
                task_id = task.id
                try:
                    async with self.db.begin_nested():
                        await self._recover_task(task)
                except IntegrityError:
                    logger.exception("Recovery failed for task %s", task_id)
                    continue
                recovered += 1
        return recovered

    async def _recover_task(self, task: Task) -> None:
        now = datetime.now(UTC)
        task.worker_id = None
        task.execution_token = None
        task.lease_expires_at = None

        if task.retry_count >= task.max_retries:
            task.status = TaskStatus.FAILED
            task.error = "Maximum retries exhausted"
            task.completed_at = now
            task.next_retry_at = None
            return

        delay = calculate_retry_delay(task.retry_count)
        retry_at = now + timedelta(seconds=delay)
        task.status = TaskStatus.RETRYING
        task.retry_count += 1
        task.next_retry_at = retry_at
        task.completed_at = None
        task.error = "Worker lease expired"

        await self.outbox_repository.create(
            OutboxEvent(
                event_type="TASK_EXECUTION_REQUESTED",
                payload={"task_id": str(task.id)},
                available_at=retry_at,
            )
        )
