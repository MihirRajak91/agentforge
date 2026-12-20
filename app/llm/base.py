from typing import Protocol

from app.llm.schemas import LLMResponse


class LLMClient(Protocol):
    async def generate(self, prompt: str) -> LLMResponse: ...
