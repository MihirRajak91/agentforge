from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status

from app.api.dependencies import DBSession
from app.core.exceptions import (
    TaskCancellationError,
    TaskNotFoundError,
)
from app.models.task import TaskStatus
from app.schemas.task import TaskCreate, TaskResponse
from app.services.task import TaskService

router = APIRouter(
    prefix="/tasks",
    tags=["Tasks"],
)


@router.post(
    "",
    response_model=TaskResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_task(
    payload: TaskCreate,
    db: DBSession,
):
    service = TaskService(db)

    task = await service.create_task(
        task_type=payload.type,
        task_input=payload.input,
        config=payload.config,
    )

    return task


@router.get(
    "/{task_id}",
    response_model=TaskResponse,
)
async def get_task(
    task_id: UUID,
    db: DBSession,
):
    service = TaskService(db)

    task = await service.get_task(task_id)

    if task is None:
        raise HTTPException(
            status_code=404,
            detail="Task not found",
        )

    return task


@router.get("", response_model=list[TaskResponse])
async def list_tasks(
    db: DBSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: TaskStatus | None = None,
):
    service = TaskService(db)

    return await service.list_tasks(
        limit=limit,
        offset=offset,
        status=status,
    )

@router.post(
    "/{task_id}/cancel",
    response_model=TaskResponse,
    status_code=200,
)
async def cancel_task(
    task_id: UUID,
    db: DBSession,
):
    service = TaskService(db)

    try:
        return await service.cancel_task(task_id)

    except TaskNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except TaskCancellationError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc
