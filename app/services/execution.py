import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import and_, or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import RetryableTaskError
from app.core.retry import calculate_retry_delay
from app.models.task import Task, TaskStatus

logger = logging.getLogger(__name__)


class TaskExecutionService:

    def __init__(self, db: AsyncSession):
        self.db = db

    async def process(self, task_input: dict) -> dict:
        # Simulate AI execution
        await asyncio.sleep(10)

        return {
            "message": "Task executed successfully",
            "processed_input": task_input,
        }

    async def execute(self, task_id: UUID):

        # Transaction 1: Claim the task
        async with self.db.begin():
            statement = (
                update(Task)
                .where(
                    Task.id == task_id,
                    or_(
                        Task.status == TaskStatus.PENDING,
                        and_(
                            Task.status == TaskStatus.RETRYING,
                            Task.next_retry_at <= datetime.now(UTC),
                        ),
                    ),
                )
                .values(
                    status=TaskStatus.RUNNING,
                    started_at=datetime.now(UTC),
                    next_retry_at=None,
                )
                .returning(
                    Task.input,
                    Task.retry_count,
                    Task.max_retries,
                )
            )

            result = await self.db.execute(statement)
            row = result.one_or_none()

            if row is None:
                return

            task_input, retry_count, max_retries = row

        # Execute the task outside the transaction
        try:
            output = await self.process(task_input)

        except RetryableTaskError:
            if retry_count < max_retries:
                delay = calculate_retry_delay(retry_count)
                async with self.db.begin():
                    await self.db.execute(
                        update(Task)
                        .where(
                            Task.id == task_id,
                            Task.status == TaskStatus.RUNNING,
                        )
                        .values(
                            status=TaskStatus.RETRYING,
                            retry_count=retry_count + 1,
                            next_retry_at=datetime.now(UTC) + timedelta(seconds=delay),
                            error="Temporary processing failure",
                        )
                    )
                return delay

            async with self.db.begin():
                await self.db.execute(
                    update(Task)
                    .where(
                        Task.id == task_id,
                        Task.status == TaskStatus.RUNNING,
                    )
                    .values(
                        status=TaskStatus.FAILED,
                        error="Maximum retries exhausted",
                        completed_at=datetime.now(UTC),
                    )
                )
            raise

        except Exception:
            logger.exception(
                "Task execution failed: %s", task_id
            )

            # Record failure
            async with self.db.begin():
                await self.db.execute(
                    update(Task)
                    .where(
                        Task.id == task_id,
                        Task.status == TaskStatus.RUNNING,
                    )
                    .values(
                        status=TaskStatus.FAILED,
                        error="Task processing failed",
                        completed_at=datetime.now(UTC),
                    )
                )

            raise

        # Transaction 2: Save successful result
        async with self.db.begin():
            await self.db.execute(
                update(Task)
                .where(
                    Task.id == task_id,
                    Task.status == TaskStatus.RUNNING,
                )
                .values(
                    status=TaskStatus.COMPLETED,
                    result=output,
                    error=None,
                    completed_at=datetime.now(UTC),
                )
            )
