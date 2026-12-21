"""One read-only tool for the library attendance example."""

from typing import Literal

from pydantic import BaseModel, Field, Json

from app.llm.extraction import VisitorCount
from app.llm.schemas import LLMResponse, LLMUsage


def minimum_visitors(visitors: VisitorCount) -> int:
    if visitors.comparison == "greater_than":
        return visitors.count + 1
    return visitors.count


def attendance_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "minimum_visitors",
            "description": (
                "Calculate the smallest possible number of visitors. "
                "Pass the count and comparison as stated in the source."
            ),
            "parameters": VisitorCount.model_json_schema(),
        },
    }


class AttendanceFunction(BaseModel):
    name: Literal["minimum_visitors"]
    arguments: Json[VisitorCount]


class AttendanceCall(BaseModel):
    id: str = Field(pattern=r"\S")
    type: Literal["function"]
    function: AttendanceFunction


class AttendanceResult(BaseModel):
    arguments: VisitorCount
    minimum: int
    first_turn: LLMUsage
    answer: LLMResponse
