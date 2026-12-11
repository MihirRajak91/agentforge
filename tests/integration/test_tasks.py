from uuid import uuid4

import pytest
from sqlalchemy.engine import make_url

from app.workers.tasks import fetch_task_worker


@pytest.fixture(autouse=True)
def publish_task(monkeypatch):
    published_task_ids = []
    monkeypatch.setattr(fetch_task_worker, "delay", published_task_ids.append)
    return published_task_ids


def test_database_configuration(client):
    engine = client.app.state.db_engine

    assert make_url(engine.url).database == "agentforge_test"


def test_create_task(
    clean_tasks,
    client,
    mock_task_publish,
):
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

    mock_task_publish.assert_called_once_with(
        data["id"]
    )


def test_get_task(
    clean_tasks,
    client,
    mock_task_publish,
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

        assert response.status_code == 201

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

        assert response.status_code == 201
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

    assert response.status_code == 201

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
