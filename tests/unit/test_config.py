import os

import pytest
from pydantic import ValidationError

from app.core.config import Settings

TEST_DATABASE_URL = "postgresql+asyncpg://localhost/test"


def test_default_settings(monkeypatch: pytest.MonkeyPatch):
    for name in tuple(os.environ):
        if name.lower() in Settings.model_fields:
            monkeypatch.delenv(name)

    settings = Settings(database_url=TEST_DATABASE_URL, _env_file=None)

    assert settings.app_name == "AgentForge"
    assert settings.app_env == "development"
    assert settings.debug is False
    assert settings.max_retries == 3
    assert settings.llm_timeout == 30.0
    assert settings.worker_heartbeat_seconds < settings.worker_lease_seconds


@pytest.mark.parametrize("heartbeat", [30, 31])
def test_invalid_worker_timing(heartbeat: int):
    with pytest.raises(
        ValidationError, match="Heartbeat interval must be shorter than lease duration"
    ):
        Settings(
            database_url=TEST_DATABASE_URL,
            worker_heartbeat_seconds=heartbeat,
            worker_lease_seconds=30,
            _env_file=None,
        )


def test_environment_settings(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("MAX_RETRIES", "7")

    settings = Settings(database_url=TEST_DATABASE_URL, _env_file=None)

    assert settings.debug is True
    assert settings.max_retries == 7


@pytest.mark.parametrize("max_retries", [-1, 11, "hello"])
def test_invalid_retries(max_retries: int | str):
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            database_url=TEST_DATABASE_URL, max_retries=max_retries, _env_file=None
        )

    assert exc_info.value.errors()[0]["loc"] == ("max_retries",)


@pytest.mark.parametrize("max_retries", [0, 3, 10])
def test_valid_retries(max_retries: int):
    settings = Settings(
        database_url=TEST_DATABASE_URL, max_retries=max_retries, _env_file=None
    )

    assert settings.max_retries == max_retries


@pytest.mark.parametrize("llm_timeout", [0, -1, "hello"])
def test_invalid_timeout(llm_timeout: int | str):
    with pytest.raises(ValidationError) as exc_info:
        Settings(
            database_url=TEST_DATABASE_URL, llm_timeout=llm_timeout, _env_file=None
        )

    assert exc_info.value.errors()[0]["loc"] == ("llm_timeout",)


@pytest.mark.parametrize("llm_timeout", [0.1, 30.0, 60.0])
def test_valid_timeout(llm_timeout: float):
    settings = Settings(
        database_url=TEST_DATABASE_URL, llm_timeout=llm_timeout, _env_file=None
    )

    assert settings.llm_timeout == llm_timeout
