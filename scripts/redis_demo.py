import asyncio

from redis.asyncio import Redis

from app.core.config import get_settings


async def main():
    settings = get_settings()

    client = Redis.from_url(
        settings.redis_url,
        decode_responses=True,
    )

    try:
        await client.set("username", "AgentForge")

        value = await client.get("username")

        print(value)

    finally:
        await client.aclose()


asyncio.run(main())