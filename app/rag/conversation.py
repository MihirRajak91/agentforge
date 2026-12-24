"""Local library conversations with one remembered subject per thread and source."""

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

# A small library vocabulary keeps this first experiment deterministic.
SUBJECT = re.compile(
    r"\b(laptop kit|laptop|study room|room key|library card|charger|reservation)\b",
    re.IGNORECASE,
)
OBJECT_IT = re.compile(
    r"\b(borrow|return|renew|keep|reserve|book|collect|use)\s+it\b", re.IGNORECASE
)


class Turn(TypedDict):
    question: str


class Reply(TypedDict):
    resolved_question: str | None
    result: dict | None


class Conversation(Turn, Reply, total=False):
    subject: str | None


def resolve(question: str, subject: str | None) -> str | None:
    """Ask for clarification if an object pronoun has no clear referent."""
    if not OBJECT_IT.search(question):
        return question
    if not subject or SUBJECT.search(question):
        return None
    return OBJECT_IT.sub(lambda m: f"{m[1]} the {subject}", question)


async def converse(
    question: str,
    *,
    thread_id: str,
    source: str,
    database: Path,
    answer: Callable[[str], Awaitable[dict]],
    user_id: str | None = None,
) -> Reply:
    if not thread_id.strip():
        raise ValueError("Enter a nonempty thread ID")

    async def respond(state: Conversation) -> dict:
        resolved = resolve(state["question"], state.get("subject"))
        if resolved is None:
            return {"subject": None, "resolved_question": None, "result": None}

        # Memory helps interpret the question. Only fresh retrieval supplies evidence.
        result = await answer(resolved)
        subjects = set(SUBJECT.findall(resolved.casefold()))
        subject = subjects.pop() if result["answered"] and len(subjects) == 1 else None
        return {"subject": subject, "resolved_question": resolved, "result": result}

    builder = StateGraph(Conversation, input_schema=Turn, output_schema=Reply)
    builder.add_node(respond)
    builder.add_edge(START, "respond")
    builder.add_edge("respond", END)
    # Preserve existing unprofiled threads and isolate named profiles.
    scope = [source, thread_id] if user_id is None else [user_id, source, thread_id]
    key = json.dumps(scope)
    config = {"configurable": {"thread_id": key}}
    database.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        graph = builder.compile(checkpointer=saver, name="library_conversation")
        return await graph.ainvoke({"question": question}, config=config)
