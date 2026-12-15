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
    broker_transport_options={"socket_connect_timeout": 5, "socket_timeout": 5},
    beat_schedule={
        "publish-outbox": {
            "task": "agentforge.publish_outbox",
            "schedule": 5.0,
            "options": {"expires": 5},
        },
        "recover-expired-tasks": {
            "task": "agentforge.recover_expired_tasks",
            "schedule": 30.0,
            "options": {"expires": 30},
        },
    },
)
