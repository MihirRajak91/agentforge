"""Reusable chat templates for short factual summaries."""

from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)


def summary_messages(document: str, *, examples: bool = False) -> list[Message]:
    if not document.strip():
        raise ValueError("A document is required")
    messages = [
        Message(
            role="system",
            content=(
                "Summarize the report in one sentence of at most 25 words. "
                "Lead with the decision. Preserve dates, durations and attendance figures. "
                "Use only facts from the report."
            ),
        )
    ]
    if examples:
        for report, summary in [
            (
                (
                    "The pool tested evening hours for two weeks. 90 residents attended. "
                    "The city extended evening hours through May."
                ),
                "The city extended evening pool hours through May after a two-week trial drew 90 residents.",
            ),
            (
                "A four-day bus pilot attracted 310 riders. The council ended it on April 5.",
                "The council ended the bus pilot on April 5 after four days and 310 riders.",
            ),
        ]:
            messages.extend(
                [
                    Message(role="user", content=report),
                    Message(role="assistant", content=summary),
                ]
            )
    messages.append(Message(role="user", content=document))
    return messages
