from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.task import Task, TaskStatus


class TaskRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_by_id(self, task_id: UUID) -> Task | None:
        return await self.db.get(Task, task_id)

    async def create(self, task: Task) -> Task:
        self.db.add(task)
        await self.db.flush()

        return task

    async def list_tasks(
        self,
        limit: int = 10,
        offset: int = 0,
        status: TaskStatus | None = None,
    ) -> list[Task]:

        query = select(Task)

        if status is not None:
            query = query.where(Task.status == status)

        query = (
            query.order_by(Task.created_at.desc(), Task.id.desc())
            .limit(limit)
            .offset(offset)
        )

        result = await self.db.execute(query)

        return list(result.scalars().all())

    async def cancel(self, task_id: UUID) -> Task | None:
        statement = (
            update(Task)
            .where(
                Task.id == task_id,
                Task.status.in_([
                    TaskStatus.PENDING,
                    TaskStatus.RUNNING,
                    TaskStatus.RETRYING,
                ]),
            )
            .values(
                status=TaskStatus.CANCELLED,
                worker_id=None,
                execution_token=None,
                lease_expires_at=None,
                completed_at=datetime.now(UTC),
                next_retry_at=None,
                error=None,
            )
            .returning(Task)
        )

        result = await self.db.execute(statement)

        return result.scalar_one_or_none()

    async def renew_lease(
    self,
    task_id: UUID,
    execution_token: UUID,
    lease_seconds: int,
) -> bool:

        now = datetime.now(UTC)

        statement = (
            update(Task)
            .where(
                Task.id == task_id,
                Task.status == TaskStatus.RUNNING,
                Task.execution_token == execution_token,
                Task.lease_expires_at > now,
            )
            .values(
                heartbeat_at=now,
                lease_expires_at=(
                    now + timedelta(seconds=lease_seconds)
                ),
            )
            .returning(Task.id)
        )

        result = await self.db.execute(statement)

        return result.scalar_one_or_none() is not None

    async def get_expired_tasks_for_update(
        self,
        batch_size: int = 100,
    ) -> list[Task]:
        now = datetime.now(UTC)

        statement = (
            select(Task)
            .where(
                Task.status == TaskStatus.RUNNING,
                Task.lease_expires_at <= now,
            )
            .order_by(Task.lease_expires_at.asc(), Task.id.asc())
            .limit(batch_size)
            .with_for_update(skip_locked=True)
        )

        result = await self.db.execute(statement)

        return list(result.scalars().all())
