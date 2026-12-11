from unittest.mock import AsyncMock

import pytest
import asyncio
from datetime import UTC, datetime, timedelta

from app.infrastructure.database import create_db_engine, create_session_factory
from app.models.task import Task, TaskStatus
from app.repositories.task import TaskRepository
from app.services.execution import TaskExecutionService
from app.core.exceptions import (
    RetryableTaskError,
    PermanentTaskError,
)


@pytest.mark.asyncio
async def test_execute_task_failure(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange: Create a pending task
        async with factory.begin() as db:
            repository = TaskRepository(db)

            task = Task(
                type="summarization",
                input={"text": "Hello"},
            )

            await repository.create(task)
            task_id = task.id

        # Act: Simulate processing failure
        async with factory() as db:
            service = TaskExecutionService(db)

            service.process = AsyncMock(side_effect=RuntimeError("LLM unavailable"))

            with pytest.raises(RuntimeError, match="LLM unavailable"):
                await service.execute(task_id)

        # Assert: Verify database state
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task is not None
            assert task.status == TaskStatus.FAILED
            assert task.error == "Task processing failed"
            assert task.result is None
            assert task.started_at is not None
            assert task.completed_at is not None

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_duplicate_execution(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange: Create a pending task
        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                )

                await repository.create(task)
                task_id = task.id

        process_mock = AsyncMock(
            return_value={"summary": "Test summary"}
        )

        # Act: First execution
        async with factory() as db:
            service = TaskExecutionService(db)
            service.process = process_mock

            await service.execute(task_id)

        # Act: Duplicate execution
        async with factory() as db:
            service = TaskExecutionService(db)
            service.process = process_mock

            await service.execute(task_id)

        # Assert: Processing happened only once
        process_mock.assert_awaited_once_with(
            {"text": "Hello"}
        )

        # Verify database state
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.COMPLETED
            assert task.result == {
                "summary": "Test summary"
            }

    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_concurrent_execution(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange: Create a pending task
        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                )

                await repository.create(task)
                task_id = task.id

        async def simulate_processing(task_input):
            await asyncio.sleep(0.1)
            return {"summary": "Test summary"}

        process_mock = AsyncMock(
            side_effect=simulate_processing
        )

        # Simulate an independent worker
        async def worker():
            async with factory() as db:
                service = TaskExecutionService(db)
                service.process = process_mock

                await service.execute(task_id)

        # Act: Run two workers concurrently
        await asyncio.gather(
            worker(),
            worker(),
        )

        # Assert: Only one processing call
        process_mock.assert_awaited_once_with(
            {"text": "Hello"}
        )

        # Verify database state
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task is not None
            assert task.status == TaskStatus.COMPLETED
            assert task.result == {
                "summary": "Test summary"
            }

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_retryable_failure(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange
        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                    max_retries=3,
                )

                await repository.create(task)
                task_id = task.id

        # Act
        async with factory() as db:
            service = TaskExecutionService(db)

            service.process = AsyncMock(
                side_effect=RetryableTaskError(
                    "LLM provider unavailable"
                )
            )

            before_execution = datetime.now(UTC)

            delay = await service.execute(task_id)

        # Assert
        assert delay == 2

        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task is not None
            assert task.status == TaskStatus.RETRYING
            assert task.retry_count == 1
            assert task.max_retries == 3
            assert task.next_retry_at is not None
            assert task.next_retry_at > before_execution
            assert task.completed_at is None
            assert task.result is None
            assert task.error == "Temporary processing failure"

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_premature_retry(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange
        next_retry_at = datetime.now(UTC) + timedelta(minutes=5)

        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                    status=TaskStatus.RETRYING,
                    retry_count=1,
                    max_retries=3,
                    next_retry_at=next_retry_at,
                )

                await repository.create(task)
                task_id = task.id

        # Act
        async with factory() as db:
            service = TaskExecutionService(db)

            service.process = AsyncMock(
                return_value={"summary": "Test summary"}
            )

            result = await service.execute(task_id)

            # Assert: Processing never happened
            service.process.assert_not_awaited()

        assert result is None

        # Verify database state remains unchanged
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.RETRYING
            assert task.retry_count == 1
            assert task.next_retry_at == next_retry_at
            assert task.result is None

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_successful_retry(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange
        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                    status=TaskStatus.RETRYING,
                    retry_count=1,
                    max_retries=3,
                    next_retry_at=(
                        datetime.now(UTC)
                        - timedelta(seconds=10)
                    ),
                    error="Temporary processing failure",
                )

                await repository.create(task)
                task_id = task.id

        # Act
        async with factory() as db:
            service = TaskExecutionService(db)

            service.process = AsyncMock(
                return_value={"summary": "Test summary"}
            )

            result = await service.execute(task_id)

            service.process.assert_awaited_once_with(
                {"text": "Hello"}
            )

        assert result is None

        # Assert
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.COMPLETED
            assert task.retry_count == 1
            assert task.next_retry_at is None
            assert task.error is None
            assert task.completed_at is not None
            assert task.result == {
                "summary": "Test summary"
            }

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_retry_exhaustion(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange
        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                    status=TaskStatus.RETRYING,
                    retry_count=3,
                    max_retries=3,
                    next_retry_at=(
                        datetime.now(UTC)
                        - timedelta(seconds=10)
                    ),
                )

                await repository.create(task)
                task_id = task.id

        # Act
        async with factory() as db:
            service = TaskExecutionService(db)

            service.process = AsyncMock(
                side_effect=RetryableTaskError(
                    "LLM provider unavailable"
                )
            )

            with pytest.raises(RetryableTaskError):
                await service.execute(task_id)

            service.process.assert_awaited_once()

        # Assert
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.FAILED
            assert task.retry_count == 3
            assert task.next_retry_at is None
            assert task.completed_at is not None
            assert task.result is None
            assert task.error == "Maximum retries exhausted"

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_permanent_failure(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    try:
        # Arrange
        async with factory() as db:
            async with db.begin():
                repository = TaskRepository(db)

                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                    max_retries=3,
                )

                await repository.create(task)
                task_id = task.id

        # Act
        async with factory() as db:
            service = TaskExecutionService(db)

            service.process = AsyncMock(
                side_effect=PermanentTaskError(
                    "Unsupported task type"
                )
            )

            with pytest.raises(PermanentTaskError):
                await service.execute(task_id)

            service.process.assert_awaited_once()

        # Assert
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.FAILED
            assert task.retry_count == 0
            assert task.max_retries == 3
            assert task.next_retry_at is None
            assert task.completed_at is not None
            assert task.result is None
            assert task.error == "Task processing failed"

    finally:
        await engine.dispose()