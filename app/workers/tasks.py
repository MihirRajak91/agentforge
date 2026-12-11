import asyncio
from uuid import UUID

from app.core.config import get_settings
from app.infrastructure.celery_app import celery_app
from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)
from app.repositories.task import TaskRepository
from app.services.execution import TaskExecutionService


async def fetch_task(task_id: str):
    settings = get_settings()

    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)

    try:
        async with session_factory() as db:
            repository = TaskRepository(db)

            task = await repository.get_by_id(UUID(task_id))

            if task is None:
                print("Task not found")
                return

            print(f"Task ID: {task.id}")
            print(f"Task type: {task.type}")
            print(f"Task input: {task.input}")

    finally:
        await engine.dispose()


async def execute_task(task_id: str) -> int | None:
    settings = get_settings()

    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)

    try:
        async with session_factory() as db:
            service = TaskExecutionService(db)

            return await service.execute(UUID(task_id))

    finally:
        await engine.dispose()


@celery_app.task(
    bind=True,
    name="agentforge.execute_task",
    max_retries=None,
)
def execute_task_worker(self, task_id: str):
    delay = asyncio.run(execute_task(task_id))

    if delay is not None:
        raise self.retry(countdown=delay)


@celery_app.task(name="agentforge.fetch_task")
def fetch_task_worker(task_id: str):
    asyncio.run(fetch_task(task_id))
