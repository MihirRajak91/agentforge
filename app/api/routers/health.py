from asyncpg import PostgresError
from fastapi import APIRouter, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import DBSession

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("/live")
async def liveness():
    return {"status": "alive"}


@router.get("/ready")
async def readiness(db: DBSession):
    try:
        await db.execute(text("SELECT 1"))

        return {"status": "ready"}

    except (SQLAlchemyError, PostgresError, OSError) as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
