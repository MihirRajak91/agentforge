from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession


async def get_db(
    request: Request,
) -> AsyncIterator[AsyncSession]:

    session_factory = request.app.state.session_factory

    async with session_factory() as session:
        yield session


DBSession = Annotated[AsyncSession, Depends(get_db)]
