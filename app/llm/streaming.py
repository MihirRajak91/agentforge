"""Per-request LangChain metrics for visible answer text."""

from time import perf_counter

from langchain_core.callbacks import AsyncCallbackHandler


class StreamMetrics(AsyncCallbackHandler):
    run_inline = True

    def __init__(self):
        self.start = perf_counter()
        self.ttft_ms = None
        self.model = None
        self.finish_reason = None
        self.tokens = {}
        self.cost = None

    async def on_llm_new_token(self, token, *, chunk=None, **kwargs):
        if chunk is None:
            return
        message = chunk.message
        if self.ttft_ms is None and message.text.strip():
            self.ttft_ms = (perf_counter() - self.start) * 1000
        meta = message.response_metadata
        self.model = meta.get("model_name") or self.model
        self.finish_reason = meta.get("finish_reason") or self.finish_reason
        # The provider can send usage separately, after the finish reason.
        if message.usage_metadata:
            self.tokens = message.usage_metadata
        if meta.get("cost") is not None:
            self.cost = meta["cost"]

    def snapshot(self) -> dict:
        return {
            "model": self.model,
            "finish_reason": self.finish_reason,
            "ttft_ms": self.ttft_ms,
            "latency_ms": (perf_counter() - self.start) * 1000,
            "prompt_tokens": self.tokens.get("input_tokens"),
            "completion_tokens": self.tokens.get("output_tokens"),
            "total_tokens": self.tokens.get("total_tokens"),
            "cost": self.cost,
        }
