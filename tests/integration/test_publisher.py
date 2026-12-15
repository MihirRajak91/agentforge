import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete

from app.infrastructure.celery_app import celery_app
from app.infrastructure.database import create_db_engine, create_session_factory
from app.models import OutboxEvent
from app.repositories.outbox import OutboxRepository
from app.services.publisher import OutboxPublisher
from app.workers.tasks import execute_task_worker, publish_execution

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def pending(test_settings):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)
    event = OutboxEvent(
        id=uuid4(),
        event_type="TASK_EXECUTION_REQUESTED",
        payload={"task_id": str(uuid4())},
        available_at=datetime.now(UTC) - timedelta(days=1),
    )
    try:
        async with factory.begin() as db:
            db.add(event)
        yield factory, event
    finally:
        async with factory.begin() as db:
            await db.execute(delete(OutboxEvent).where(OutboxEvent.id == event.id))
        await engine.dispose()


async def test_concurrent_publishers_release_transaction_before_send(pending):
    factory, event = pending
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = asyncio.Event()
    sent = []

    def slow_send(task_id):
        sent.append(task_id)
        loop.call_soon_threadsafe(started.set)
        asyncio.run_coroutine_threadsafe(release.wait(), loop).result(timeout=10)

    async with factory() as a, factory() as b:
        first = OutboxPublisher(a, slow_send)
        second = OutboxPublisher(b, sent.append)
        worker = asyncio.create_task(first.publish_pending("a", 1))
        try:
            await asyncio.wait_for(started.wait(), 5)
            assert not a.in_transaction()
            assert await second.publish_pending("b", 1) == 0
        finally:
            release.set()
            count = await worker
        assert count == 1
        assert sent == [event.payload["task_id"]]
        row = await b.get(OutboxEvent, event.id)
        assert row.published_at is not None
        assert row.attempt_count == 1
        assert row.publication_token is row.publisher_id is row.lease_expires_at is None


async def test_reclaim_rejects_stale_success_and_failure(pending):
    factory, event = pending
    async with factory.begin() as db:
        old = await OutboxRepository(db).claim_next("a", 30)
        token = old.publication_token
    async with factory.begin() as db:
        row = await db.get(OutboxEvent, event.id)
        row.lease_expires_at = datetime.now(UTC) - timedelta(minutes=1)
    async with factory.begin() as db:
        repo = OutboxRepository(db)
        assert not await repo.finalize(event.id, token)
        new = await repo.claim_next("b", 30)
        assert new.publication_token != token
        assert new.attempt_count == 2
    async with factory.begin() as db:
        repo = OutboxRepository(db)
        assert not await repo.finalize(event.id, token, error="stale")
        assert not await repo.finalize(event.id, token)
        assert await repo.finalize(event.id, new.publication_token)


async def test_failure_backoff_and_retry(pending, monkeypatch):
    factory, event = pending
    monkeypatch.setattr("app.services.publisher.calculate_retry_delay", lambda _: 60)
    send = Mock(side_effect=[ConnectionError(), None])
    monkeypatch.setattr(execute_task_worker, "apply_async", send)
    async with factory() as db:
        publisher = OutboxPublisher(db, publish_execution)
        assert await publisher.publish_pending("a", 1) == 0
        assert await publisher.publish_pending("a", 1) == 0
        send.assert_called_once_with(args=(event.payload["task_id"],), retry=False)
    async with factory.begin() as db:
        row = await db.get(OutboxEvent, event.id)
        assert row.last_error == "ConnectionError"
        assert row.published_at is row.publication_token is row.lease_expires_at is None
        assert row.available_at >= event.created_at + timedelta(seconds=60)
        row.available_at = event.available_at
    async with factory() as db:
        assert await OutboxPublisher(db, publish_execution).publish_pending("b", 1) == 1
    async with factory() as db:
        row = await db.get(OutboxEvent, event.id)
        assert row.published_at is not None
        assert row.last_error is None
        assert row.attempt_count == 2


async def test_beat_tasks_registered():
    for name in ("publish-outbox", "recover-expired-tasks"):
        schedule = celery_app.conf.beat_schedule[name]
        assert schedule["task"] in celery_app.tasks
