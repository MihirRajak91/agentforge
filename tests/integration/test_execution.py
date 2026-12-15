import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select

from app.core.exceptions import PermanentTaskError, RetryableTaskError
from app.core.retry import calculate_retry_delay
from app.infrastructure.database import create_db_engine, create_session_factory
from app.models.outbox import OutboxEvent
from app.models.task import Task, TaskStatus
from app.repositories.task import TaskRepository
from app.services.execution import TaskExecutionService
from app.services.task import TaskService


async def execution_events(db, task_id):
    events = await db.scalars(
        select(OutboxEvent).where(OutboxEvent.payload["task_id"].astext == str(task_id))
    )
    return events.all()


def assert_ownership_released(task: Task) -> None:
    assert task.worker_id is None
    assert task.execution_token is None
    assert task.lease_expires_at is None
    assert task.heartbeat_at is not None


@pytest_asyncio.fixture
async def running_worker(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def process(task_input):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    try:
        async with factory.begin() as db:
            task = Task(type="summarization", input={"text": "Hello"})
            await TaskRepository(db).create(task)
            task_id = task.id

        async with factory() as db:
            service = TaskExecutionService(db, factory)
            service.process = process
            yield service, task_id, started, cancelled
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_ownership_loss_cancels_processing(running_worker):
    service, task_id, started, cancelled = running_worker
    replacement_token = uuid4()

    async def heartbeat(task_id, execution_token):
        await started.wait()
        async with service.session_factory.begin() as db:
            task = await db.get(Task, task_id)
            assert task.execution_token == execution_token
            task.execution_token = replacement_token

    service.heartbeat.run = heartbeat
    assert await asyncio.wait_for(service.execute(task_id), timeout=5) is None
    assert cancelled.is_set()
    async with service.session_factory() as db:
        task = await db.get(Task, task_id)
        assert task.execution_token == replacement_token
        assert task.status == TaskStatus.RUNNING
        assert task.result is None


@pytest.mark.asyncio
async def test_heartbeat_failure_propagates(running_worker):
    service, task_id, started, cancelled = running_worker
    failure = ConnectionError("Lease renewal failed")

    async def heartbeat(task_id, execution_token):
        await started.wait()
        raise failure

    service.heartbeat.run = heartbeat
    with pytest.raises(ConnectionError) as exc:
        await asyncio.wait_for(service.execute(task_id), timeout=5)
    assert exc.value is failure
    assert cancelled.is_set()
    async with service.session_factory() as db:
        task = await db.get(Task, task_id)
        assert task.status == TaskStatus.FAILED
        assert_ownership_released(task)


@pytest.mark.asyncio
async def test_parent_cancellation_stops_both_children(running_worker):
    service, task_id, started, cancelled = running_worker
    ready = asyncio.Event()
    heartbeat_cancelled = asyncio.Event()

    async def heartbeat(task_id, execution_token):
        await started.wait()
        ready.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            heartbeat_cancelled.set()
            raise

    service.heartbeat.run = heartbeat
    parent = asyncio.create_task(service.execute(task_id))
    try:
        await asyncio.wait_for(ready.wait(), timeout=5)
    finally:
        parent.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(parent, timeout=5)
    assert cancelled.is_set()
    assert heartbeat_cancelled.is_set()


@pytest.mark.asyncio
async def test_ownership_loss_wins_simultaneous_completion(running_worker):
    service, task_id, _, _ = running_worker
    # Both children finish without suspending. Keep the token valid so the
    # database ownership check cannot hide an incorrect success branch.
    service.process = AsyncMock(return_value={"message": "stale result"})
    service.heartbeat.run = AsyncMock(return_value=None)

    assert await asyncio.wait_for(service.execute(task_id), timeout=5) is None
    service.process.assert_awaited_once()
    service.heartbeat.run.assert_awaited_once()
    async with service.session_factory() as db:
        task = await db.get(Task, task_id)
        assert task.status == TaskStatus.RUNNING
        assert task.result is None
        assert task.completed_at is None


@pytest.mark.asyncio
async def test_heartbeat_lifetime(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def heartbeat(task_id, execution_token):
        async with factory() as db:
            task = await db.get(Task, task_id)
            assert task.status == TaskStatus.RUNNING
            assert task.execution_token == execution_token
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def process(task_input):
        await asyncio.wait_for(started.wait(), timeout=5)
        return {"ok": True}

    try:
        async with factory.begin() as db:
            task = Task(type="summarization", input={"text": "Hello"})
            await TaskRepository(db).create(task)
            task_id = task.id

        async with factory() as db:
            service = TaskExecutionService(db, factory)
            service.heartbeat.run = AsyncMock(side_effect=heartbeat)
            service.process = process
            await service.execute(task_id)
            assert stopped.is_set()
            await service.execute(task_id)
            service.heartbeat.run.assert_awaited_once()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_stale_worker_cannot_complete_task(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)
    replacement_token = uuid4()

    try:
        async with factory.begin() as db:
            task = Task(type="summarization", input={"text": "Hello"})
            await TaskRepository(db).create(task)
            task_id = task.id

        async def replace_token(task_input):
            async with factory.begin() as other_db:
                running = await other_db.get(Task, task_id)
                assert running.execution_token is not None
                assert running.worker_id == "celery@test"
                running.execution_token = replacement_token
            return {"message": "stale result"}

        async with factory() as db:
            service = TaskExecutionService(db, factory)
            service.process = replace_token
            await service.execute(task_id, worker_id="celery@test")

        async with factory() as db:
            task = await db.get(Task, task_id)
            assert task.execution_token == replacement_token
            assert task.status == TaskStatus.RUNNING
            assert task.result is None
            assert task.completed_at is None
    finally:
        await engine.dispose()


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
            service = TaskExecutionService(db, factory)

            service.process = AsyncMock(side_effect=RuntimeError("LLM unavailable"))

            with pytest.raises(RuntimeError, match="LLM unavailable"):
                await service.execute(task_id)

        # Assert: Verify database state
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task is not None
            assert task.status == TaskStatus.FAILED
            assert_ownership_released(task)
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
            service = TaskExecutionService(db, factory)
            service.process = process_mock

            await service.execute(task_id)

        # Act: Duplicate execution
        async with factory() as db:
            service = TaskExecutionService(db, factory)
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
            assert_ownership_released(task)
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
                service = TaskExecutionService(db, factory)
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
            service = TaskExecutionService(db, factory)

            service.process = AsyncMock(
                side_effect=RetryableTaskError(
                    "LLM provider unavailable"
                )
            )

            before_execution = datetime.now(UTC)

            await service.execute(task_id)
            after_execution = datetime.now(UTC)

        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task is not None
            assert task.status == TaskStatus.RETRYING
            assert_ownership_released(task)
            assert task.retry_count == 1
            assert task.max_retries == 3
            assert task.next_retry_at is not None
            delay = timedelta(seconds=calculate_retry_delay(0))
            assert before_execution + delay <= task.next_retry_at <= after_execution + delay
            (event,) = await execution_events(db, task_id)
            assert event.event_type == "TASK_EXECUTION_REQUESTED"
            assert event.payload == {"task_id": str(task_id)}
            assert event.available_at == task.next_retry_at
            assert event.published_at is None
            assert task.completed_at is None
            assert task.result is None
            assert task.error == "Temporary processing failure"

    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_retry_outbox_failure_rolls_back_transition(running_worker, monkeypatch):
    service, task_id, _, _ = running_worker
    service.process = AsyncMock(side_effect=RetryableTaskError("Unavailable"))
    create = service.outbox_repository.create

    async def fail_after_flush(event):
        await create(event)
        raise RuntimeError("Outbox write failed")

    monkeypatch.setattr(service.outbox_repository, "create", fail_after_flush)
    with pytest.raises(RuntimeError, match="Outbox write failed"):
        await service.execute(task_id)

    async with service.session_factory() as db:
        task = await db.get(Task, task_id)
        assert task.status == TaskStatus.RUNNING
        assert task.execution_token is not None
        assert task.lease_expires_at is not None
        assert task.retry_count == 0
        assert task.next_retry_at is None
        assert not await execution_events(db, task_id)


@pytest.mark.asyncio
async def test_stale_worker_cannot_schedule_retry(running_worker):
    service, task_id, _, _ = running_worker
    replacement_token = uuid4()

    async def lose_ownership(task_input):
        async with service.session_factory.begin() as db:
            task = await db.get(Task, task_id)
            task.execution_token = replacement_token
        raise RetryableTaskError("Unavailable")

    service.process = lose_ownership
    await service.execute(task_id)

    async with service.session_factory() as db:
        task = await db.get(Task, task_id)
        assert task.status == TaskStatus.RUNNING
        assert task.execution_token == replacement_token
        assert task.retry_count == 0
        assert not await execution_events(db, task_id)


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
            service = TaskExecutionService(db, factory)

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
            service = TaskExecutionService(db, factory)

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
            service = TaskExecutionService(db, factory)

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
            assert_ownership_released(task)
            assert task.retry_count == 3
            assert task.next_retry_at is None
            assert task.completed_at is not None
            assert task.result is None
            assert task.error == "Maximum retries exhausted"
            assert not await execution_events(db, task_id)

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
            service = TaskExecutionService(db, factory)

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

@pytest.mark.asyncio
async def test_cancel_during_execution(
    test_settings,
    clean_tasks,
):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    processing_started = asyncio.Event()
    allow_completion = asyncio.Event()

    try:
        # Arrange: Create a pending task
        async with factory() as db:
            async with db.begin():
                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                )

                db.add(task)
                await db.flush()

                task_id = task.id

        # Simulate AI processing
        async def simulate_processing(task_input):
            processing_started.set()

            await allow_completion.wait()

            return {"summary": "Test summary"}

        # Simulate worker
        async def worker():
            async with factory() as db:
                service = TaskExecutionService(db, factory)

                service.process = AsyncMock(
                    side_effect=simulate_processing
                )

                await service.execute(task_id)

        # Start worker concurrently
        worker_task = asyncio.create_task(worker())

        try:
            # Wait until worker starts processing
            await asyncio.wait_for(
                processing_started.wait(),
                timeout=5,
            )

            # Cancel using an independent session
            async with factory() as db:
                service = TaskService(db)

                task = await service.cancel_task(task_id)

                assert task.status == TaskStatus.CANCELLED

        finally:
            # Always release and finish the worker
            allow_completion.set()
            await asyncio.wait_for(worker_task, timeout=5)

        # Verify final database state
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.CANCELLED
            assert_ownership_released(task)
            assert task.result is None
            assert task.completed_at is not None

    finally:
        await engine.dispose()

@pytest.mark.asyncio
async def test_cancel_during_retryable_failure(
    test_settings,
    clean_tasks,
):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)

    processing_started = asyncio.Event()
    allow_failure = asyncio.Event()

    try:
        # Arrange
        async with factory() as db:
            async with db.begin():
                task = Task(
                    type="summarization",
                    input={"text": "Hello"},
                    max_retries=3,
                )

                db.add(task)
                await db.flush()

                task_id = task.id

        # Simulate a temporary LLM failure
        async def simulate_processing(task_input):
            processing_started.set()

            await allow_failure.wait()

            raise RetryableTaskError(
                "LLM provider unavailable"
            )

        async def worker():
            async with factory() as db:
                service = TaskExecutionService(db, factory)

                service.process = AsyncMock(
                    side_effect=simulate_processing
                )

                return await service.execute(task_id)

        worker_task = asyncio.create_task(worker())

        try:
            await asyncio.wait_for(
                processing_started.wait(),
                timeout=5,
            )

            # Cancel while processing is active
            async with factory() as db:
                service = TaskService(db)

                task = await service.cancel_task(task_id)

                assert task.status == TaskStatus.CANCELLED

        finally:
            allow_failure.set()

            await asyncio.wait_for(
                worker_task,
                timeout=5,
            )

        # Verify persisted state
        async with factory() as db:
            task = await db.get(Task, task_id)

            assert task.status == TaskStatus.CANCELLED
            assert task.retry_count == 0
            assert not await execution_events(db, task_id)
            assert task.next_retry_at is None
            assert task.error is None
            assert task.result is None
            assert task.completed_at is not None

    finally:
        await engine.dispose()
