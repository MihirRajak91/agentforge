"""Run with uv run python -m scripts.verify_pipeline against local Redis and agentforge_test."""

import argparse
import asyncio
import json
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
from app.rag import RetrievalMode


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
        # The separate vector database keeps its existing library index.
        if kwargs.get("database") != "agentforge_vectors":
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


def worker(schema, live=False):
    app = configure(schema)
    if not live:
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


async def verify_live(client, children, task_type, retrieval=None):
    from app.llm.extraction import LibraryReport, VisitorCount
    from app.llm.schemas import LLMResponse, LLMUsage
    from scripts.compare_prompts import REPORT
    from scripts.extract_report import check_sample

    start = time.monotonic()
    task_text = (
        "How long can I borrow a laptop?" if task_type == "langchain.answer" else REPORT
    )
    payload = {"type": task_type, "input": {"text": task_text}}
    if retrieval is not None:
        payload["config"] = {"retrieval": retrieval}
    response = client.post("/tasks", json=payload)
    response.raise_for_status()
    if retrieval is not None:
        assert response.json()["config"]["retrieval"] == retrieval
    task_id = response.json()["id"]
    print(task_id, task_type, flush=True)
    previous = None
    while time.monotonic() - start < 180:
        if not all(child.is_alive() for child in children):
            raise RuntimeError("Celery process exited early")
        response = client.get(f"/tasks/{task_id}")
        response.raise_for_status()
        task = response.json()
        status = task["status"]
        if status != previous:
            print(f"{time.monotonic() - start:.2f}s {status}", flush=True)
            previous = status
        if status == "completed":
            result = task["result"]
            print(json.dumps(result), flush=True)
            if task_type == "llm.summarize":
                LLMResponse.model_validate(result)
            else:
                LLMUsage.model_validate(result["usage"])
                if task_type == "langchain.extract":
                    check_sample(LibraryReport.model_validate(result["report"]))
                elif task_type == "langchain.answer":
                    if not result["answered"] or not any(
                        c["source"] == "docs/examples/library.md"
                        and c["line_start"] <= 13 <= c["line_end"]
                        and "seven days" in c["quote"]
                        for c in result["citations"]
                    ):
                        raise ValueError(
                            "Expected a citation for the laptop loan period"
                        )
                elif (
                    VisitorCount.model_validate(result["arguments"])
                    != VisitorCount(count=400, comparison="greater_than")
                    or result["minimum"] != 401
                ):
                    raise ValueError("Wrong minimum attendance for sample")
            return
        if status in ("failed", "cancelled"):
            raise RuntimeError(task["error"] or status)
        await asyncio.sleep(1)
    raise TimeoutError(f"{task_type} did not complete within 180 seconds")


async def main(live=False, langchain=None, retrieval=None):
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
                if not live and not langchain:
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
                                lease_expires_at=datetime.now(UTC)
                                - timedelta(minutes=1),
                            )
                        )
                schedule = str(Path(directory) / "beat")
                for target, args in [
                    (worker, (schema, bool(live or langchain))),
                    (beat, (schema, schedule)),
                ]:
                    child = ctx.Process(target=target, args=args)
                    child.start()
                    children.append(child)
                if langchain:
                    for name in (
                        ("attendance", "extract")
                        if langchain == "both"
                        else (langchain,)
                    ):
                        await verify_live(
                            client, children, f"langchain.{name}", retrieval
                        )
                elif live:
                    await verify_live(client, children, "llm.summarize")
                else:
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
    print("Pipeline verified. Test resources removed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--live-summary",
        action="store_true",
        help="Send a sample document to OpenRouter via the worker",
    )
    group.add_argument(
        "--live-langchain",
        choices=("extract", "attendance", "both", "answer"),
        help="Run extraction, attendance, both, or a question on the indexed library report",
    )
    parser.add_argument("--retrieval", type=RetrievalMode, choices=list(RetrievalMode))
    args = parser.parse_args()
    if args.retrieval and args.live_langchain != "answer":
        parser.error("--retrieval requires --live-langchain answer")
    asyncio.run(main(args.live_summary, args.live_langchain, args.retrieval))
