import json

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import PermanentTaskError
from app.llm.extraction import LibraryReport
from app.llm.openrouter import OpenRouterClient
from app.llm.prompts import ChatRequest, Message
from scripts.extract_report import check_sample

REPORT = {
    "decision": "Keep Sunday opening hours",
    "trial_duration_weeks": 6,
    "visitors": {"count": 400, "comparison": "greater_than"},
    "primary_audience": "students",
    "extension_until": "end of June",
}


def test_parse_library_report_json():
    report = LibraryReport.model_validate_json(json.dumps(REPORT))
    assert report.visitors.count == 400
    assert report.visitors.comparison == "greater_than"
    assert report.model_dump() == REPORT


@pytest.mark.parametrize(
    "change",
    [
        {"decision": "  "},
        {"trial_duration_weeks": 0},
        {"visitors": {"count": 400}},
        {"visitors": {"count": -1, "comparison": "exact"}},
        {"visitors": {"count": "400", "comparison": "greater_than"}},
        {"visitors": {"count": 400, "comparison": "many"}},
        {"visitors": {"count": 400, "comparison": "exact", "extra": True}},
        {"invented_field": "2026"},
    ],
)
def test_reject_invalid_report(change):
    with pytest.raises(ValidationError):
        LibraryReport.model_validate_json(json.dumps(REPORT | change))


def test_reject_truncated_json():
    with pytest.raises(ValidationError):
        LibraryReport.model_validate_json('{"decision":')


def test_schema_valid_but_inclusive_count_is_wrong_for_sample():
    wrong = REPORT | {"visitors": {"count": 400, "comparison": "at_least"}}
    with pytest.raises(ValueError, match="strictly more"):
        check_sample(LibraryReport.model_validate(wrong))


async def extract_with_reply(content):
    def respond(request):
        payload = json.loads(request.content)
        assert payload["model"] == "openrouter/free"
        assert payload["provider"]["require_parameters"] is True
        assert payload["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "LibraryReport",
                "strict": True,
                "schema": LibraryReport.model_json_schema(),
            },
        }
        return httpx.Response(
            200,
            json={
                "model": "fake",
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )

    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model="openrouter/free",
        openrouter_base_url="https://openrouter.ai/api/v1",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        request = ChatRequest(messages=[Message(role="user", content="Sample")])
        return await OpenRouterClient(http, settings).extract(request, LibraryReport)


@pytest.mark.asyncio
async def test_extract_returns_report_and_usage():
    report, result = await extract_with_reply(json.dumps(REPORT))
    check_sample(report)
    assert report.model_dump() == REPORT
    assert result.total_tokens == 30


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ['{"decision":', '{"decision":"Keep hours"}'])
async def test_extract_rejects_invalid_model_reply(content):
    with pytest.raises(PermanentTaskError, match="Invalid structured output"):
        await extract_with_reply(content)
