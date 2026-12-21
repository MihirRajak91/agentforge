from unittest.mock import AsyncMock

import pytest

from app.infrastructure.database import create_db_engine, create_session_factory
from app.llm.base import LibraryWorkflows
from app.llm.schemas import LLMResponse
from app.models.task import Task, TaskStatus
from app.rag import RetrievalMode
from app.repositories.task import TaskRepository
from app.services.execution import TaskExecutionService


@pytest.mark.parametrize("invalid", ["unknown", None, 12, ["hybrid"]])
def test_invalid_retrieval_mode_rejected_before_queueing(client, invalid):
    payload = {
        "type": "langchain.answer",
        "input": {"text": "Laptop loan duration?"},
        "config": {"retrieval": invalid},
    }
    response = client.post("/tasks", json=payload)
    assert response.status_code == 422
    assert "config.retrieval" in response.text


@pytest.mark.asyncio
async def test_summary_saved_once(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)
    calls = []
    try:
        async with factory.begin() as db:
            task = Task(type="llm.summarize", input={"text": "Sample document"})
            await TaskRepository(db).create(task)
            task_id = task.id

        async with factory() as db:

            class FakeClient:
                async def generate(self, prompt: str) -> LLMResponse:
                    assert not db.in_transaction()
                    calls.append(prompt)
                    return LLMResponse(
                        content="Summary",
                        model="fake",
                        prompt_tokens=4,
                        completion_tokens=1,
                        total_tokens=5,
                        finish_reason="stop",
                        latency_ms=1,
                    )

            service = TaskExecutionService(db, factory, FakeClient())
            await service.execute(task_id)
            await service.execute(task_id)
            assert len(calls) == 1
            assert "Sample document" in calls[0]
            saved = await db.get(Task, task_id)
            assert saved.status == TaskStatus.COMPLETED
            assert saved.result["content"] == "Summary"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task_type,method,config,expected",
    [
        ("langchain.answer", "answer", {}, {"answered": False, "citations": []}),
        ("langchain.answer", "answer", {"retrieval": "hybrid"}, {"answered": True}),
        ("langchain.attendance", "attendance", {}, {"minimum": 401}),
        ("langchain.extract", "extract", {}, {"report": {"trial_duration_weeks": 6}}),
    ],
)
async def test_library_task_saved_once(
    test_settings, clean_tasks, task_type, method, config, expected
):
    engine = create_db_engine(test_settings)
    factory = create_session_factory(engine)
    text = "Over 400 visitors attended a six-week trial."
    try:
        async with factory.begin() as db:
            task = Task(type=task_type, input={"text": text}, config=config)
            await TaskRepository(db).create(task)
            task_id = task.id

        async with factory() as db:

            async def run_workflow(document, **kwargs):
                assert not db.in_transaction()
                assert document == text
                return expected

            library = AsyncMock(spec=LibraryWorkflows)
            workflow = getattr(library, method)
            workflow.side_effect = run_workflow
            service = TaskExecutionService(db, factory, library=library)
            await service.execute(task_id)
            await service.execute(task_id)
            if method == "answer":
                workflow.assert_awaited_once_with(
                    text, retrieval=RetrievalMode(config.get("retrieval", "dense"))
                )
            else:
                workflow.assert_awaited_once_with(text)
            saved = await db.get(Task, task_id)
            assert saved.status == TaskStatus.COMPLETED
            assert saved.result == expected
    finally:
        await engine.dispose()
