"""Resolve answer formatting for one request without writing to the profile."""

import asyncio
import logging

from redis.exceptions import RedisError

from app.core.config import get_settings
from app.infrastructure.redis import create_redis_client
from app.rag.preferences import AnswerPreferences, preference_namespace, preferences

logger = logging.getLogger(__name__)
DEFAULTS = AnswerPreferences(language="english", length="normal")


def _keys(user_id: str) -> dict[str, str]:
    namespace = ":".join(preference_namespace(user_id))
    return {
        field: f"agentforge:{namespace}:temporary:{field}"
        for field in AnswerPreferences.model_fields
    }


async def set_temporary(user_id: str, changes: AnswerPreferences, ttl: int) -> None:
    """Each supplied field gets its own expiry. Other fields keep their old TTL."""
    values = changes.model_dump(exclude_none=True)
    if not values or type(ttl) is not int or ttl <= 0:
        raise ValueError("Supply a preference and a positive --ttl in seconds")
    keys = _keys(user_id)
    async with (
        create_redis_client(get_settings()) as client,
        client.pipeline(transaction=True) as pipe,
    ):
        for field, value in values.items():
            pipe.set(keys[field], value, ex=ttl)
        await pipe.execute()


async def clear_temporary(user_id: str) -> None:
    keys = _keys(user_id)
    async with create_redis_client(get_settings()) as client:
        await client.delete(*keys.values())


async def read_temporary(user_id: str) -> AnswerPreferences:
    keys = _keys(user_id)
    async with create_redis_client(get_settings()) as client:
        values = await client.mget(list(keys.values()))
    return AnswerPreferences.model_validate(dict(zip(keys, values, strict=True)))


async def effective_preferences(
    user_id: str | None, request: AnswerPreferences
) -> AnswerPreferences:
    """Apply request > Redis > SQLite > defaults independently per field."""
    values = DEFAULTS.model_dump()
    if user_id is not None:
        saved = await preferences(user_id)
        values.update(saved.model_dump(exclude_none=True))
        try:
            async with asyncio.timeout(3):
                temporary = await read_temporary(user_id)
        except RedisError, TimeoutError:
            logger.warning("Redis unavailable. Skipping temporary preferences.")
        else:
            values.update(temporary.model_dump(exclude_none=True))
    values.update(request.model_dump(exclude_none=True))
    return AnswerPreferences.model_validate(values)
