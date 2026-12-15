import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.config import get_settings
from app.repositories.task import TaskRepository


class HeartbeatService:

    def __init__(self, session_factory: async_sessionmaker):
        self.session_factory = session_factory
        self.settings = get_settings()

    async def run(
        self,
        task_id: UUID,
        execution_token: UUID,
    ) -> None:

        while True:

            await asyncio.sleep(
                self.settings.worker_heartbeat_seconds
            )

            async with self.session_factory() as db:

                repository = TaskRepository(db)

                async with db.begin():

                    renewed = await repository.renew_lease(
                        task_id=task_id,
                        execution_token=execution_token,
                        lease_seconds=(
                            self.settings.worker_lease_seconds
                        ),
                    )

            if not renewed:
                return