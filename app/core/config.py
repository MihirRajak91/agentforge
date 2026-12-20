from functools import lru_cache

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "AgentForge"
    app_env: str = "development"
    debug: bool = False

    max_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout: float = Field(default=30.0, gt=0)
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    database_url: str
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=10, ge=0)
    db_pool_timeout: float = Field(default=30.0, gt=0)

    celery_broker_url: str = "redis://127.0.0.1:6379/1"
    celery_result_backend: str = "redis://127.0.0.1:6379/0"

    redis_url: str = "redis://localhost:6379/0"

    test_database_url: str | None = None

    worker_lease_seconds: int = Field(
        default=30,
        gt=0,
    )

    worker_heartbeat_seconds: int = Field(
        default=10,
        gt=0,
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    @model_validator(mode="after")
    def validate_worker_timing(self):
        if self.worker_heartbeat_seconds >= self.worker_lease_seconds:
            raise ValueError(
                "Heartbeat interval must be shorter than lease duration"
            )

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
