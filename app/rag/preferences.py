"""Explicit local answer preferences shared across one user's threads."""

import re
from pathlib import Path
from typing import Literal

from langgraph.store.sqlite import AsyncSqliteStore
from pydantic import BaseModel, ConfigDict

Language = Literal["english", "nepali"]
Length = Literal["short", "normal"]


class AnswerPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    language: Language | None = None
    length: Length | None = None

    def instructions(self) -> str:
        text = ""
        if self.language:
            text += (
                f" Write the answer field only in natural {self.language.title()}."
                " Preserve the exact meaning and quantities."
                " Put quotes and passage numbers only in evidence,"
                " copying each quote verbatim in the source language."
            )
        if self.length == "short":
            text += " Prefer one short sentence while preserving required facts."
        return text


def preference_namespace(user_id: str) -> tuple[str, str, str]:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", user_id):
        raise ValueError("Use 1-64 letters, digits, underscores or hyphens for --user")
    return ("users", user_id, "preferences")


async def preferences(
    user_id: str,
    *,
    language: Language | None = None,
    length: Length | None = None,
    clear: bool = False,
) -> AnswerPreferences:
    """Read by default. Only explicit edits write to the LangGraph store."""
    namespace = preference_namespace(user_id)
    changes = AnswerPreferences(language=language, length=length).model_dump(
        exclude_none=True
    )
    if clear and changes:
        raise ValueError("Use --clear separately from preference updates")
    path = Path.home() / ".agentforge" / "preferences.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteStore.from_conn_string(str(path)) as store:
        await store.setup()
        if clear:
            await store.adelete(namespace, "answer")
            return AnswerPreferences()
        item = await store.aget(namespace, "answer")
        saved = AnswerPreferences.model_validate(item.value if item else {})
        if changes:
            saved = saved.model_copy(update=changes)
            await store.aput(namespace, "answer", saved.model_dump(exclude_none=True))
        return saved
