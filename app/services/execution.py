import asyncio
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.task import Task, TaskStatus


class TaskExecutionService:

    def __init__(self, db: AsyncSession):
        self.db = db

    async def execute(self, task_id: UUID):

        # Transaction 1: Claim the task
        async with self.db.begin():
            statement = (
                update(Task)
                .where(
                    Task.id == task_id,
                    Task.status == TaskStatus.PENDING,
                )
                .values(
                    status=TaskStatus.RUNNING,
                    started_at=datetime.now(UTC),
                )
                .returning(Task.input)
            )

            result = await self.db.execute(statement)
            row = result.one_or_none()

            if row is None:
                return

            task_input = row[0]

        # Simulate AI execution
        await asyncio.sleep(10)

        output = {
            "message": "Task executed successfully",
            "processed_input": task_input,
        }

        # Transaction 2: Save the result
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
                    completed_at=datetime.now(UTC),
                )
            )