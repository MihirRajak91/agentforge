from typing import Protocol

from app.llm.schemas import LLMResponse
from app.rag import RetrievalMode


class LLMClient(Protocol):
    async def generate(self, prompt: str) -> LLMResponse: ...


class LibraryWorkflows(Protocol):
    async def answer(
        self, question: str, *, retrieval: RetrievalMode = RetrievalMode.DENSE
    ) -> dict: ...

    async def extract(self, text: str) -> dict: ...

    async def attendance(self, text: str) -> dict: ...
