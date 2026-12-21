import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import and_, or_, update
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
)

from app.core.config import get_settings
from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.core.retry import calculate_retry_delay
from app.llm.base import LibraryWorkflows, LLMClient
from app.models.outbox import OutboxEvent
from app.models.task import Task, TaskStatus
from app.rag import RetrievalMode
from app.repositories.outbox import OutboxRepository
from app.services.heartbeat import HeartbeatService

logger = logging.getLogger(__name__)


class TaskExecutionService:
    def __init__(
        self,
        db: AsyncSession,
        session_factory: async_sessionmaker,
        llm_client: LLMClient | None = None,
        library: LibraryWorkflows | None = None,
    ):
        self.llm_client = llm_client
        self.library = library
        self.db = db
        self.session_factory = session_factory
        self.outbox_repository = OutboxRepository(db)

        self.heartbeat = HeartbeatService(session_factory)

    @staticmethod
    def _text(task_input: dict) -> str:
        text = task_input.get("text")
        if not isinstance(text, str) or not text.strip():
            raise PermanentTaskError("Expected non-empty input.text")
        return text

    async def summarize(self, task_input: dict) -> dict:
        text = self._text(task_input)
        if self.llm_client is None:
            raise PermanentTaskError("Missing LLM client")
        response = await self.llm_client.generate(
            f"Summarize the following text in one sentence.\n\n{text}"
        )
        return response.model_dump()

    async def _dispatch(self, task_type: str, task_input: dict, config: dict) -> dict:
        if task_type == "llm.summarize":
            return await self.summarize(task_input)
        if task_type.startswith("langchain."):
            if self.library is None:
                raise PermanentTaskError("Missing library workflows")
            text = self._text(task_input)
            if task_type == "langchain.answer":
                mode = RetrievalMode(config.get("retrieval", RetrievalMode.DENSE))
                return await self.library.answer(text, retrieval=mode)
            if task_type == "langchain.extract":
                return await self.library.extract(text)
            if task_type == "langchain.attendance":
                return await self.library.attendance(text)
            raise PermanentTaskError("Unsupported LangChain task")
        return await self.process(task_input)

    async def process(self, task_input: dict) -> dict:
        # Simulate AI execution
        await asyncio.sleep(10)

        return {
            "message": "Task executed successfully",
            "processed_input": task_input,
        }

    async def execute(
        self,
        task_id: UUID,
        worker_id: str = "local-worker",
    ) -> None:
        settings = get_settings()
        execution_token = uuid4()
        now = datetime.now(UTC)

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
                            Task.next_retry_at <= now,
                        ),
                    ),
                )
                .values(
                    status=TaskStatus.RUNNING,
                    started_at=now,
                    next_retry_at=None,
                    worker_id=worker_id,
                    execution_token=execution_token,
                    heartbeat_at=now,
                    lease_expires_at=(
                        now + timedelta(seconds=settings.worker_lease_seconds)
                    ),
                )
                .returning(
                    Task.type,
                    Task.input,
                    Task.config,
                    Task.retry_count,
                    Task.max_retries,
                )
            )

            result = await self.db.execute(statement)
            row = result.one_or_none()

            if row is None:
                return

            task_type, task_input, config, retry_count, max_retries = row

        process_task = asyncio.create_task(
            self._dispatch(task_type, task_input, config)
        )

        heartbeat_task = asyncio.create_task(
            self.heartbeat.run(task_id, execution_token)
        )

        # Execute the task outside the transaction
        try:
            done, _ = await asyncio.wait(
                {process_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if heartbeat_task in done:
                heartbeat_task.result()
                logger.warning("Ownership lost for task %s", task_id)
                return

            output = process_task.result()

        except RetryableTaskError:
            if retry_count < max_retries:
                delay = calculate_retry_delay(retry_count)
                retry_at = datetime.now(UTC) + timedelta(seconds=delay)

                async with self.db.begin():
                    statement = (
                        update(Task)
                        .where(
                            Task.id == task_id,
                            Task.status == TaskStatus.RUNNING,
                            Task.execution_token == execution_token,
                        )
                        .values(
                            status=TaskStatus.RETRYING,
                            worker_id=None,
                            execution_token=None,
                            lease_expires_at=None,
                            retry_count=retry_count + 1,
                            next_retry_at=retry_at,
                            error="Temporary processing failure",
                        )
                        .returning(Task.id)
                    )

                    # Only the worker that transitioned the task may schedule it.
                    if await self.db.scalar(statement) is None:
                        return

                    await self.outbox_repository.create(
                        OutboxEvent(
                            event_type="TASK_EXECUTION_REQUESTED",
                            payload={"task_id": str(task_id)},
                            available_at=retry_at,
                        )
                    )
                return

            async with self.db.begin():
                await self.db.execute(
                    update(Task)
                    .where(
                        Task.id == task_id,
                        Task.status == TaskStatus.RUNNING,
                        Task.execution_token == execution_token,
                    )
                    .values(
                        status=TaskStatus.FAILED,
                        worker_id=None,
                        execution_token=None,
                        lease_expires_at=None,
                        error="Maximum retries exhausted",
                        completed_at=datetime.now(UTC),
                    )
                )

            raise

        except Exception:
            logger.exception("Task execution failed: %s", task_id)

            # Record failure
            async with self.db.begin():
                await self.db.execute(
                    update(Task)
                    .where(
                        Task.id == task_id,
                        Task.status == TaskStatus.RUNNING,
                        Task.execution_token == execution_token,
                    )
                    .values(
                        status=TaskStatus.FAILED,
                        worker_id=None,
                        execution_token=None,
                        lease_expires_at=None,
                        error="Task processing failed",
                        completed_at=datetime.now(UTC),
                    )
                )

            raise

        else:
            # Transaction 2: Save successful result
            async with self.db.begin():
                await self.db.execute(
                    update(Task)
                    .where(
                        Task.id == task_id,
                        Task.status == TaskStatus.RUNNING,
                        Task.execution_token == execution_token,
                    )
                    .values(
                        status=TaskStatus.COMPLETED,
                        worker_id=None,
                        execution_token=None,
                        lease_expires_at=None,
                        result=output,
                        error=None,
                        completed_at=datetime.now(UTC),
                    )
                )
        finally:
            process_task.cancel()
            heartbeat_task.cancel()
            await asyncio.gather(
                process_task,
                heartbeat_task,
                return_exceptions=True,
            )
