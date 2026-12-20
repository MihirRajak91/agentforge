import pytest

from app.infrastructure.database import create_db_engine, create_session_factory
from app.llm.schemas import LLMResponse
from app.models.task import Task, TaskStatus
from app.repositories.task import TaskRepository
from app.services.execution import TaskExecutionService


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
