from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.task import Task


class TaskRepository:

    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_by_id(self, task_id: UUID) -> Task | None:
        return await self.db.get(Task, task_id)

    async def create(self, task: Task) -> Task:
        self.db.add(task)
        await self.db.flush()

        return task