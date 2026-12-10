from uuid import UUID

from sqlalchemy import select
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
