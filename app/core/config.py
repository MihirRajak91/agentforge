from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "AgentForge"
    app_env: str = "development"
    debug: bool = False
    max_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout: float = Field(default=30.0, gt=0)
