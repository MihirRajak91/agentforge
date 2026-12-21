"""Structured output for the library trial report."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class VisitorCount(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    count: int = Field(ge=0, description="The number stated in the report.")
    comparison: Literal["exact", "greater_than", "at_least"] = Field(
        description=(
            "Use greater_than for 'over' or 'more than' (exclusive), "
            "at_least for 'at least' or 'or more' (inclusive), "
            "and exact for an unqualified count."
        )
    )


class LibraryReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    decision: str = Field(min_length=1)
    trial_duration_weeks: int = Field(gt=0)
    visitors: VisitorCount
    primary_audience: str = Field(min_length=1)
    extension_until: str = Field(
        min_length=1, description="Keep the source wording without inventing a date."
    )
