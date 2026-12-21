from pydantic import BaseModel, ConfigDict, Field


class LLMUsage(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)

    model: str = Field(min_length=1)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    finish_reason: str = Field(min_length=1)
    latency_ms: float = Field(ge=0)
    cost: float | None = Field(default=None, ge=0)


class LLMResponse(LLMUsage):
    content: str = Field(min_length=1)
