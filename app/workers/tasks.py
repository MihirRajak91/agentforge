import asyncio
from uuid import UUID

import httpx

from app.core.config import get_settings
from app.infrastructure.celery_app import celery_app
from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)
from app.llm.langchain_library import LangChainLibrary
from app.llm.openrouter import OpenRouterClient
from app.repositories.task import TaskRepository
from app.services.execution import TaskExecutionService
from app.services.publisher import OutboxPublisher
from app.services.recovery import TaskRecoveryService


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


async def execute_task(
    task_id: str,
    worker_id: str,
) -> None:
    settings = get_settings()

    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)

    try:
        async with session_factory() as db, httpx.AsyncClient() as http:
            service = TaskExecutionService(
                db,
                session_factory,
                llm_client=OpenRouterClient(http, settings),
                library=LangChainLibrary(http, settings),
            )

            await service.execute(
                UUID(task_id),
                worker_id=worker_id,
            )

    finally:
        await engine.dispose()


@celery_app.task(
    bind=True,
    name="agentforge.execute_task",
)
def execute_task_worker(self, task_id: str):
    asyncio.run(
        execute_task(
            task_id,
            worker_id=self.request.hostname,
        )
    )


@celery_app.task(name="agentforge.fetch_task")
def fetch_task_worker(task_id: str):
    asyncio.run(fetch_task(task_id))


def publish_execution(task_id: str) -> None:
    execute_task_worker.apply_async(args=(task_id,), retry=False)


async def publish_outbox(publisher_id: str) -> int:
    engine = create_db_engine(get_settings())
    try:
        async with create_session_factory(engine)() as db:
            return await OutboxPublisher(db, publish_execution).publish_pending(
                publisher_id
            )
    finally:
        await engine.dispose()


async def recover_expired_tasks() -> int:
    engine = create_db_engine(get_settings())
    try:
        async with create_session_factory(engine)() as db:
            return await TaskRecoveryService(db).recover_expired_tasks()
    finally:
        await engine.dispose()


@celery_app.task(bind=True, name="agentforge.publish_outbox")
def publish_outbox_worker(self):
    return asyncio.run(publish_outbox(self.request.hostname))


@celery_app.task(name="agentforge.recover_expired_tasks")
def recover_expired_tasks_worker():
    return asyncio.run(recover_expired_tasks())
