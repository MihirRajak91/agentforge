from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "agentforge",
    broker=settings.celery_broker_url,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    task_ignore_result=True,
)