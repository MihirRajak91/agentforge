from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    engine = create_db_engine(settings)

    try:
        session_factory = create_session_factory(engine)

        app.state.db_engine = engine
        app.state.session_factory = session_factory

        yield

    finally:
        await engine.dispose()
