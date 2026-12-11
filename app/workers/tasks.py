import asyncio
from datetime import UTC, datetime
from uuid import UUID

from app.core.config import get_settings
from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)
from app.models.task import TaskStatus
from app.repositories.task import TaskRepository
from app.services.executor import run_task
from app.workers.celery_app import celery_app


async def _execute_task(task_id: str):
    settings = get_settings()

    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)

    try:
        # Stage 1: Mark task as running
        async with session_factory() as db, db.begin():
            repository = TaskRepository(db)
            task = await repository.get_by_id(UUID(task_id))

            if task is None:
                raise ValueError("Task not found")

            if task.status != TaskStatus.PENDING:
                return {"status": "skipped"}

            task.status = TaskStatus.RUNNING
            task.started_at = datetime.now(UTC)

            task_type = task.type
            task_input = task.input

        # Stage 2: Execute without a database transaction
        try:
            result = await run_task(task_type, task_input)

        except Exception as exc:
            # Save failure
            async with session_factory() as db, db.begin():
                repository = TaskRepository(db)
                task = await repository.get_by_id(UUID(task_id))

                if task is not None:
                    task.status = TaskStatus.FAILED
                    task.error = str(exc)
                    task.completed_at = datetime.now(UTC)

            raise

        # Stage 3: Save successful result
        async with session_factory() as db, db.begin():
            repository = TaskRepository(db)
            task = await repository.get_by_id(UUID(task_id))

            if task is None:
                raise ValueError("Task not found")

            task.result = result
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now(UTC)

        return result

    finally:
        await engine.dispose()


@celery_app.task
def execute_task(task_id: str):
    return asyncio.run(_execute_task(task_id))
