from typing import Any


async def run_task(
    task_type: str,
    task_input: dict[str, Any],
) -> dict[str, Any]:

    raise RuntimeError("Simulated LLM failure")