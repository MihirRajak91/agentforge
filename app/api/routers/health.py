from typing import Annotated

from asyncpg import PostgresError
from fastapi import APIRouter, Depends, HTTPException
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import DBSession, get_redis

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live")
async def liveness():
    return {"status": "alive"}


@router.get("/ready")
async def readiness(
    db: DBSession,
    redis: Annotated[Redis, Depends(get_redis)],
):
    try:
        await db.execute(text("SELECT 1"))
    except (SQLAlchemyError, PostgresError, OSError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Database unavailable",
        ) from exc

    try:
        await redis.ping()
    except RedisError as exc:
        raise HTTPException(
            status_code=503,
            detail="Redis unavailable",
        ) from exc

    return {"status": "ready"}
