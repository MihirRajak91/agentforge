"""Shared request format and abstention handling for answer evaluation."""

import json

from app.llm.prompts import ChatRequest, Message
from app.rag.qa import NO_ANSWER


def is_abstention(answer: str | None) -> bool:
    return answer is None or answer.strip() in ("", NO_ANSWER)


def request(instruction: str, **data) -> ChatRequest:
    return ChatRequest(
        messages=[
            Message(role="system", content=instruction),
            Message(role="user", content=json.dumps(data, ensure_ascii=False)),
        ],
        temperature=0,
    )
