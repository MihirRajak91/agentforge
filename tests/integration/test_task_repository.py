import pytest

from sqlalchemy import func, select

from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)
from app.models.task import Task
from app.repositories.task import TaskRepository


@pytest.mark.asyncio
async def test_transaction_rollback(test_settings, clean_tasks):
    engine = create_db_engine(test_settings)
    session_factory = create_session_factory(engine)

    try:
        async with session_factory() as db:
            repository = TaskRepository(db)

            with pytest.raises(RuntimeError):
                async with db.begin():
                    task = Task(
                        type="summarization",
                        input={"text": "Test rollback"},
                    )

                    await repository.create(task)

                    raise RuntimeError("Simulated failure")

        async with session_factory() as db:
            result = await db.execute(
                select(func.count()).select_from(Task)
            )

            assert result.scalar_one() == 0

    finally:
        await engine.dispose()