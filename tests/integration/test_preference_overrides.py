"""Exercise real Redis expiration with disposable profiles and local SQLite."""

import asyncio
import os
from pathlib import Path
from uuid import uuid4

import pytest

from app.rag.overrides import (
    clear_temporary,
    effective_preferences,
    read_temporary,
    set_temporary,
)
from app.rag.preferences import AnswerPreferences, preferences


@pytest.mark.skipif(
    os.getenv("AGENTFORGE_TEST_REDIS") != "1", reason="Requires local Redis"
)
@pytest.mark.asyncio
async def test_independent_expiry_and_isolation(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    user = f"test-{uuid4().hex}"
    other = f"test-{uuid4().hex}"
    empty = AnswerPreferences()
    saved = await preferences(user, language="nepali", length="short")
    try:
        await set_temporary(user, AnswerPreferences(length="normal"), 60)
        await set_temporary(user, AnswerPreferences(language="english"), 2)
        assert await read_temporary(user) == AnswerPreferences(
            language="english", length="normal"
        )
        assert await read_temporary(other) == empty
        assert await effective_preferences(
            user, AnswerPreferences(language="nepali")
        ) == AnswerPreferences(language="nepali", length="normal")
        await asyncio.sleep(2.1)
        assert await read_temporary(user) == AnswerPreferences(length="normal")
        assert await effective_preferences(user, empty) == AnswerPreferences(
            language="nepali", length="normal"
        )
        await set_temporary(other, AnswerPreferences(language="nepali"), 60)
        await clear_temporary(user)
        assert await read_temporary(other) == AnswerPreferences(language="nepali")
        assert await effective_preferences(user, empty) == saved
        assert await preferences(user) == saved
    finally:
        await clear_temporary(user)
        await clear_temporary(other)
