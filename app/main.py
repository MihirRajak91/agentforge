from fastapi import FastAPI

from app.api.routers.health import router as health_router
from app.api.routers.stream import router as stream_router
from app.api.routers.tasks import router as task_router
from app.core.config import get_settings
from app.core.lifespan import lifespan


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        debug=settings.debug,
        version="0.1.0",
        lifespan=lifespan,
    )

    app.include_router(health_router)
    app.include_router(task_router)
    app.include_router(stream_router)

    return app


app = create_app()
