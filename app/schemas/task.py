from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1, max_length=50)

    input: dict[str, Any]

    config: dict[str, Any] = Field(default_factory=dict)