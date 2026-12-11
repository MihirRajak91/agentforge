from asyncio import to_thread
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.task import Task, TaskStatus
from app.repositories.task import TaskRepository
from app.workers.tasks import execute_task_worker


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

        await to_thread(
            execute_task_worker.delay,
            str(task.id),
        )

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
            limit=limit, offset=offset, status=status
        )
