import asyncio

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import get_settings
from app.main import create_app


@pytest.fixture
def test_settings(monkeypatch):
    get_settings.cache_clear()

    settings = get_settings()
    test_url = settings.test_database_url

    if not test_url:
        pytest.fail("TEST_DATABASE_URL is not configured")

    if make_url(test_url).database != "agentforge_test":
        pytest.fail("Invalid test database")

    monkeypatch.setenv("DATABASE_URL", test_url)
    get_settings.cache_clear()

    try:
        yield get_settings()
    finally:
        get_settings.cache_clear()


@pytest.fixture
def app(test_settings):
    return create_app()


async def clear_tasks(database_url: str):
    engine = create_async_engine(database_url)

    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "DELETE FROM outbox_events "
                    "WHERE event_type = 'TASK_EXECUTION_REQUESTED' "
                    "AND payload->>'task_id' IN (SELECT id::text FROM tasks)"
                )
            )
            await conn.execute(text("DELETE FROM tasks"))
    finally:
        await engine.dispose()


@pytest.fixture
def clean_tasks(test_settings):
    database_url = test_settings.database_url

    asyncio.run(clear_tasks(database_url))

    try:
        yield
    finally:
        asyncio.run(clear_tasks(database_url))
