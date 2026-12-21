from datetime import datetime
from typing import Any, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.task import TaskStatus
from app.rag import RetrievalMode


class TaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1, max_length=50)

    input: dict[str, Any]

    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_retrieval(self) -> Self:
        if (
            self.type == "langchain.answer"
            and self.config.get("retrieval", RetrievalMode.DENSE) not in RetrievalMode
        ):
            raise ValueError("config.retrieval must be dense or hybrid")
        return self


class TaskResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    type: str
    status: TaskStatus

    input: dict[str, Any]
    config: dict[str, Any]

    result: dict[str, Any] | None
    error: str | None

    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
