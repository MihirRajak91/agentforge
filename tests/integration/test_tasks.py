import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.engine import make_url

from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)
from app.models.outbox import OutboxEvent
from app.models.task import Task, TaskStatus
from app.repositories.outbox import OutboxRepository


def test_database_configuration(client):
    engine = client.app.state.db_engine

    assert make_url(engine.url).database == "agentforge_test"


async def read_creation(test_settings, task_id):
    engine = create_db_engine(test_settings)
    try:
        async with create_session_factory(engine)() as db:
            task = await db.get(Task, UUID(task_id))
            events = await db.scalars(
                select(OutboxEvent).where(OutboxEvent.payload["task_id"].astext == task_id)
            )
            return task, events.all()
    finally:
        await engine.dispose()


def test_create_task(clean_tasks, client, test_settings):
    payload = {
        "type": "summarization",
        "input": {"text": "Hello AgentForge"},
    }

    response = client.post("/tasks", json=payload)

    assert response.status_code == 202

    data = response.json()

    assert data["type"] == "summarization"
    assert data["status"] == "pending"
    assert data["input"] == payload["input"]
    assert data["config"] == {}
    assert data["result"] is None

    task, events = asyncio.run(read_creation(test_settings, data["id"]))
    assert task.status == TaskStatus.PENDING
    (event,) = events
    assert event.event_type == "TASK_EXECUTION_REQUESTED"
    assert event.payload == {"task_id": data["id"]}
    assert event.available_at == event.created_at
    assert event.published_at is None
    assert event.attempt_count == 0


def test_creation_rolls_back_both_inserts(clean_tasks, client, test_settings, monkeypatch):
    create = OutboxRepository.create
    task_ids = []

    async def fail_after_flush(repository, event):
        await create(repository, event)
        task_ids.append(event.payload["task_id"])
        raise RuntimeError("Failure after outbox flush")

    monkeypatch.setattr(OutboxRepository, "create", fail_after_flush)
    with pytest.raises(RuntimeError, match="Failure after outbox flush"):
        client.post("/tasks", json={"type": "summarization", "input": {"text": "Hello"}})

    (task_id,) = task_ids
    assert asyncio.run(read_creation(test_settings, task_id)) == (None, [])


def test_get_task(
    clean_tasks,
    client,
):
    payload = {
        "type": "summarization",
        "input": {"text": "Hello AgentForge"},
    }

    create_response = client.post(
        "/tasks",
        json=payload,
    )

    assert create_response.status_code == 202

    task_id = create_response.json()["id"]

    response = client.get(f"/tasks/{task_id}")

    assert response.status_code == 200
    assert response.json()["id"] == task_id
    assert response.json()["status"] == "pending"


def test_get_nonexistent_task(clean_tasks, client):
    task_id = uuid4()

    response = client.get(f"/tasks/{task_id}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Task not found"


def test_get_invalid_uuid(client):
    response = client.get("/tasks/invalid-id")

    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"type": "", "input": {}},
        {"type": "summarization"},
        {"input": {"text": "Hello"}},
        {"type": "a" * 51, "input": {}},
        {"type": "summarization", "input": "hello"},
        {
            "type": "summarization",
            "input": {},
            "status": "completed",
        },
    ],
)
def test_create_invalid_task(client, payload):
    response = client.post("/tasks", json=payload)

    assert response.status_code == 422


def test_list_tasks(clean_tasks, client):
    for i in range(3):
        response = client.post(
            "/tasks",
            json={
                "type": "summarization",
                "input": {"text": f"Task {i}"},
            },
        )

        assert response.status_code == 202

    response = client.get("/tasks")

    assert response.status_code == 200
    assert len(response.json()) == 3


def test_task_pagination(clean_tasks, client):
    task_ids = []

    for i in range(5):
        response = client.post(
            "/tasks",
            json={
                "type": "summarization",
                "input": {"text": f"Task {i}"},
            },
        )

        assert response.status_code == 202
        task_ids.append(response.json()["id"])

    page_one = client.get("/tasks?limit=2&offset=0")
    page_two = client.get("/tasks?limit=2&offset=2")

    assert page_one.status_code == 200
    assert page_two.status_code == 200

    first_ids = [task["id"] for task in page_one.json()]
    second_ids = [task["id"] for task in page_two.json()]

    assert len(first_ids) == 2
    assert len(second_ids) == 2

    assert set(first_ids).isdisjoint(second_ids)
    assert set(first_ids + second_ids).issubset(task_ids)


def test_filter_tasks(clean_tasks, client):
    response = client.post(
        "/tasks",
        json={
            "type": "summarization",
            "input": {"text": "Hello"},
        },
    )

    assert response.status_code == 202

    pending = client.get("/tasks?status=pending")
    completed = client.get("/tasks?status=completed")

    assert pending.status_code == 200
    assert completed.status_code == 200

    assert len(pending.json()) == 1
    assert pending.json()[0]["status"] == "pending"

    assert completed.json() == []


@pytest.mark.parametrize(
    "query",
    [
        "limit=0",
        "limit=-1",
        "limit=101",
        "limit=hello",
        "offset=-1",
        "offset=hello",
        "status=unknown",
    ],
)
def test_invalid_query_parameters(client, query):
    response = client.get(f"/tasks?{query}")

    assert response.status_code == 422

def test_cancel_pending_task(
    client,
    clean_tasks,
):
    # Arrange
    response = client.post(
        "/tasks",
        json={
            "type": "summarization",
            "input": {"text": "Hello"},
        },
    )

    assert response.status_code == 202

    task_id = response.json()["id"]

    # Act
    response = client.post(
        f"/tasks/{task_id}/cancel"
    )

    # Assert
    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "cancelled"
    assert data["completed_at"] is not None
    assert data["result"] is None
    assert data["error"] is None

    # Verify persisted state
    response = client.get(f"/tasks/{task_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"

def test_cancel_task_twice(
    client,
    clean_tasks,
):

    response = client.post(
        "/tasks",
        json={
            "type": "summarization",
            "input": {"text": "Hello"},
        },
    )

    assert response.status_code == 202
    task_id = response.json()["id"]

    first_response = client.post(
        f"/tasks/{task_id}/cancel"
    )

    second_response = client.post(
        f"/tasks/{task_id}/cancel"
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    assert first_response.json() == second_response.json()

def test_cancel_nonexistent_task(client, clean_tasks):
    task_id = uuid4()

    response = client.post(
        f"/tasks/{task_id}/cancel"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Task not found"

@pytest.mark.parametrize(
    "initial_status, expected_code, expected_status",
    [
        (TaskStatus.COMPLETED, 409, "completed"),
        (TaskStatus.FAILED, 409, "failed"),
        (TaskStatus.RETRYING, 200, "cancelled"),
        (TaskStatus.RUNNING, 200, "cancelled"),
    ],
)
def test_cancel_task_by_status(
    client,
    clean_tasks,
    test_settings,
    initial_status,
    expected_code,
    expected_status,
):
    async def create_task():
        engine = create_db_engine(test_settings)
        factory = create_session_factory(engine)

        try:
            async with factory() as db:
                async with db.begin():
                    task = Task(
                        type="summarization",
                        input={"text": "Hello"},
                        status=initial_status,
                    )

                    if initial_status == TaskStatus.RETRYING:
                        task.retry_count = 1
                        task.next_retry_at = (
                            datetime.now(UTC)
                            + timedelta(minutes=5)
                        )

                    db.add(task)
                    await db.flush()

                    return task.id

        finally:
            await engine.dispose()

    # Arrange
    task_id = asyncio.run(create_task())

    # Act
    response = client.post(
        f"/tasks/{task_id}/cancel"
    )

    # Assert
    assert response.status_code == expected_code

    response = client.get(f"/tasks/{task_id}")

    assert response.status_code == 200
    assert response.json()["status"] == expected_status
