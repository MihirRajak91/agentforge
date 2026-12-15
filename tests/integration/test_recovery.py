import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete, select

from app.core.retry import calculate_retry_delay
from app.infrastructure.database import create_db_engine, create_session_factory
from app.models import OutboxEvent, Task, TaskStatus
from app.repositories.task import TaskRepository
from app.services.recovery import TaskRecoveryService
from app.workers.tasks import execute_task_worker, publish_outbox, recover_expired_tasks

pytestmark = pytest.mark.asyncio


def expired_task(minutes=1, retries=0):
    expiry = datetime.now(UTC) - timedelta(minutes=minutes)
    return Task(
        id=uuid4(),
        type="summarization",
        input={},
        status=TaskStatus.RUNNING,
        worker_id="stale-worker",
        execution_token=uuid4(),
        heartbeat_at=expiry - timedelta(seconds=30),
        lease_expires_at=expiry,
        retry_count=retries,
        max_retries=3,
    )


@pytest_asyncio.fixture
async def factory(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    sessions = create_session_factory(engine)
    try:
        yield sessions
    finally:
        try:
            async with sessions.begin() as db:
                ids = [str(i) for i in await db.scalars(select(Task.id))]
                await db.execute(
                    delete(OutboxEvent).where(
                        OutboxEvent.payload["task_id"].astext.in_(ids)
                    )
                )
        finally:
            await engine.dispose()


async def events_for(db, *tasks):
    query = select(OutboxEvent).where(
        OutboxEvent.payload["task_id"].astext.in_([str(t.id) for t in tasks])
    )
    return list(await db.scalars(query))


async def test_recovery_schedules_one_retry_and_handles_exhaustion(factory):
    retry = expired_task(retries=1)
    exhausted = expired_task(retries=3)
    active = expired_task(minutes=-10)
    cancelled = expired_task()
    cancelled.status = TaskStatus.CANCELLED
    async with factory.begin() as db:
        db.add_all([retry, exhausted, active, cancelled])

    before = datetime.now(UTC)
    async with factory() as db:
        service = TaskRecoveryService(db)
        assert await service.recover_expired_tasks() == 2
        assert await service.recover_expired_tasks() == 0
    after = datetime.now(UTC)

    async with factory() as db:
        pending = await db.get(Task, retry.id)
        failed = await db.get(Task, exhausted.id)
        for task, original in [(pending, retry), (failed, exhausted)]:
            assert task.worker_id is None
            assert task.execution_token is None
            assert task.lease_expires_at is None
            assert task.heartbeat_at == original.heartbeat_at

        assert pending.status == TaskStatus.RETRYING
        assert pending.retry_count == 2
        assert pending.error == "Worker lease expired"
        assert pending.completed_at is None
        delay = timedelta(seconds=calculate_retry_delay(1))
        assert before + delay <= pending.next_retry_at <= after + delay
        (event,) = await events_for(db, retry, exhausted, active, cancelled)
        assert event.event_type == "TASK_EXECUTION_REQUESTED"
        assert event.payload == {"task_id": str(retry.id)}
        assert event.available_at == pending.next_retry_at
        assert event.published_at is None

        assert failed.status == TaskStatus.FAILED
        assert failed.retry_count == 3
        assert failed.error == "Maximum retries exhausted"
        assert failed.next_retry_at is None
        assert before <= failed.completed_at <= after
        assert (await db.get(Task, active.id)).execution_token == active.execution_token
        assert (await db.get(Task, cancelled.id)).status == TaskStatus.CANCELLED


async def test_integrity_error_rolls_back_only_one_recovery(factory, monkeypatch):
    first, broken, last = [expired_task(n) for n in (3, 2, 1)]
    async with factory.begin() as db:
        db.add_all([first, broken, last])

    async with factory() as db:
        service = TaskRecoveryService(db)
        create = service.outbox_repository.create

        async def violate_constraint(event):
            if event.payload["task_id"] == str(broken.id):
                event.event_type = None
            return await create(event)

        monkeypatch.setattr(service.outbox_repository, "create", violate_constraint)
        assert await service.recover_expired_tasks() == 2

    async with factory() as db:
        unchanged = await db.get(Task, broken.id)
        assert unchanged.status == TaskStatus.RUNNING
        assert unchanged.execution_token == broken.execution_token
        assert unchanged.retry_count == 0
        events = await events_for(db, first, broken, last)
        assert sorted(e.payload["task_id"] for e in events) == sorted(
            [str(first.id), str(last.id)]
        )
        for task in (first, last):
            assert (await db.get(Task, task.id)).status == TaskStatus.RETRYING


async def test_unexpected_failure_rolls_back_entire_batch(factory, monkeypatch):
    first, last = expired_task(2), expired_task(1)
    async with factory.begin() as db:
        db.add_all([first, last])
    async with factory() as db:
        service = TaskRecoveryService(db)
        create = service.outbox_repository.create

        async def fail_second(event):
            if event.payload["task_id"] == str(last.id):
                raise RuntimeError("publisher configuration error")
            return await create(event)

        monkeypatch.setattr(service.outbox_repository, "create", fail_second)
        with pytest.raises(RuntimeError, match="configuration error"):
            await service.recover_expired_tasks()

    async with factory() as db:
        assert not await events_for(db, first, last)
        for task in (first, last):
            assert (await db.get(Task, task.id)).execution_token == task.execution_token


async def test_recovery_skips_locked_rows_and_limits_batch(factory):
    locked, next_task, remaining = [expired_task(n) for n in (3, 2, 1)]
    async with factory.begin() as db:
        db.add_all([locked, next_task, remaining])

    async with factory.begin() as other:
        (row,) = await TaskRepository(other).get_expired_tasks_for_update(1)
        assert row.id == locked.id
        async with factory() as db:
            service = TaskRecoveryService(db)
            assert await asyncio.wait_for(service.recover_expired_tasks(1), 5) == 1
        (event,) = await events_for(other, locked, next_task, remaining)
        assert event.payload["task_id"] == str(next_task.id)

    async with factory() as db:
        assert await TaskRecoveryService(db).recover_expired_tasks() == 2
        assert len(await events_for(db, locked, next_task, remaining)) == 3


async def test_recovery_worker_to_publisher(factory, monkeypatch):
    task = expired_task()
    async with factory.begin() as db:
        db.add(task)
    sent = []

    def send(*, args, retry):
        sent.append((args, retry))

    monkeypatch.setattr(execute_task_worker, "apply_async", send)
    monkeypatch.setattr("app.services.recovery.calculate_retry_delay", lambda _: 0)
    assert await recover_expired_tasks() == 1
    assert await publish_outbox("publisher") == 1
    assert await publish_outbox("publisher") == 0
    assert sent == [((str(task.id),), False)]
    async with factory() as db:
        (event,) = await events_for(db, task)
        assert event.published_at is not None
        assert event.publication_token is None
