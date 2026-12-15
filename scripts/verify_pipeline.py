"""Run with uv run python -m scripts.verify_pipeline against local Redis and agentforge_test."""

import asyncio
import multiprocessing
import os
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from redis import Redis
from sqlalchemy import event, select
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from app.core.config import get_settings


def configure(schema):
    settings = get_settings()
    url = settings.test_database_url
    if not url or make_url(url).database != "agentforge_test":
        raise RuntimeError("Expected TEST_DATABASE_URL pointing to agentforge_test")
    os.environ["DATABASE_URL"] = url
    os.environ["WORKER_HEARTBEAT_SECONDS"] = "2"
    get_settings.cache_clear()

    @event.listens_for(Engine, "do_connect")
    def set_schema(dialect, record, args, kwargs):
        kwargs["server_settings"] = {"search_path": schema}

    from app.infrastructure.celery_app import celery_app

    celery_app.conf.update(
        task_default_queue=schema,
        worker_enable_remote_control=False,
        broker_transport_options={
            **celery_app.conf.broker_transport_options,
            "global_keyprefix": schema + ":",
        },
    )
    return celery_app


def worker(schema):
    app = configure(schema)
    from app.core.exceptions import RetryableTaskError
    from app.services.execution import TaskExecutionService

    process = TaskExecutionService.process
    failed = False

    async def fail_once(self, task_input):
        nonlocal failed
        if task_input["case"] == "retry" and not failed:
            failed = True
            raise RetryableTaskError("Injected transient failure")
        return await process(self, task_input)

    TaskExecutionService.process = fail_once
    app.worker_main(
        [
            "worker",
            "-P",
            "solo",
            "-c",
            "1",
            "-Q",
            schema,
            "--without-gossip",
            "--without-mingle",
            "--without-heartbeat",
            "-l",
            "INFO",
        ]
    )


def beat(schema, schedule):
    app = configure(schema)
    app.Beat(schedule=schedule, loglevel="INFO", pidfile=None).run()


async def verify(factory, children):
    from app.models import OutboxEvent, Task, TaskStatus

    deadline = time.monotonic() + 150
    previous = None
    while time.monotonic() < deadline:
        if not all(child.is_alive() for child in children):
            raise RuntimeError("Celery process exited early")
        async with factory() as db:
            tasks = list(await db.scalars(select(Task)))
            events = list(await db.scalars(select(OutboxEvent)))
        states = {t.input["case"]: (t.status.value, t.retry_count) for t in tasks}
        if states != previous:
            print(states, flush=True)
            previous = states
        if len(tasks) == 3 and all(t.status == TaskStatus.COMPLETED for t in tasks):
            assert len(events) == 4
            for task in tasks:
                case = task.input["case"]
                assert task.retry_count == int(case != "normal")
                assert task.result["processed_input"] == task.input
                assert task.heartbeat_at > task.started_at
                assert task.execution_token is None and task.worker_id is None
                requests = [e for e in events if e.payload["task_id"] == str(task.id)]
                assert len(requests) == (2 if case == "retry" else 1)
                for request in requests:
                    assert request.published_at >= request.available_at
                    assert request.publication_token is None
                    assert request.attempt_count == 1
            return
        await asyncio.sleep(1)
    raise TimeoutError(f"Pipeline did not complete: {previous}")


async def main():
    schema = "af_verify_" + uuid4().hex
    configure(schema)
    from app.infrastructure.database import create_db_engine, create_session_factory
    from app.main import create_app
    from app.models import Base, Task, TaskStatus

    settings = get_settings()
    broker = Redis.from_url(settings.celery_broker_url, socket_connect_timeout=5)
    broker.ping()
    engine = create_db_engine(settings)
    factory = create_session_factory(engine)
    ctx = multiprocessing.get_context("spawn")
    children = []
    async with engine.begin() as conn:
        await conn.execute(CreateSchema(schema))
        await conn.run_sync(Base.metadata.create_all)

    with tempfile.TemporaryDirectory() as directory:
        try:
            with TestClient(create_app()) as client:
                for case in ("normal", "retry"):
                    response = client.post(
                        "/tasks",
                        json={
                            "type": "summarization",
                            "input": {"case": case},
                        },
                    )
                    assert response.status_code == 202, response.text
                async with factory.begin() as db:
                    db.add(
                        Task(
                            type="summarization",
                            input={"case": "expired"},
                            status=TaskStatus.RUNNING,
                            worker_id="crashed",
                            execution_token=uuid4(),
                            lease_expires_at=datetime.now(UTC) - timedelta(minutes=1),
                        )
                    )
                schedule = str(Path(directory) / "beat")
                for target, args in [(worker, (schema,)), (beat, (schema, schedule))]:
                    child = ctx.Process(target=target, args=args)
                    child.start()
                    children.append(child)
                await verify(factory, children)
        finally:
            for child in reversed(children):
                child.terminate()
                child.join(10)
            async with engine.begin() as conn:
                await conn.execute(DropSchema(schema, cascade=True))
            await engine.dispose()
            for key in broker.scan_iter(match=schema + ":*"):
                broker.delete(key)
            broker.close()
    print(
        "Verified three completed tasks and four published events. Test resources removed."
    )


if __name__ == "__main__":
    asyncio.run(main())
