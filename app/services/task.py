from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.task import Task, TaskStatus
from app.repositories.task import TaskRepository


class TaskService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.repository = TaskRepository(db)

    async def create_task(
        self,
        task_type: str,
        task_input: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> Task:

        task = Task(
            type=task_type,
            input=task_input,
            config=config if config is not None else {},
        )

        async with self.db.begin():
            await self.repository.create(task)

        return task

    async def get_task(self, task_id: UUID) -> Task | None:
        return await self.repository.get_by_id(task_id)

    async def list_tasks(
        self,
        limit: int = 10,
        offset: int = 0,
        status: TaskStatus | None = None,
    ) -> list[Task]:

        return await self.repository.list_tasks(
            limit=limit,
            offset=offset,
            status=status,
        )
