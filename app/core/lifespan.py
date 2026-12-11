from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.infrastructure.database import (
    create_db_engine,
    create_session_factory,
)
from app.infrastructure.redis import create_redis_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    engine = create_db_engine(settings)

    try:
        app.state.db_engine = engine
        app.state.session_factory = create_session_factory(engine)

        redis_client = create_redis_client(settings)

        try:
            app.state.redis = redis_client

            yield

        finally:
            await redis_client.aclose()

    finally:
        await engine.dispose()