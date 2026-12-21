import asyncio
import json

import httpx
import pytest

from app.api.routers.stream import stream_http
from app.core.config import Settings, get_settings

URL = "/llm/stream"


def frame(content=None, *, reason=None, usage=None, reasoning=None):
    delta = {"role": "assistant", "content": content}
    if reasoning:
        delta["reasoning"] = reasoning
    data = {
        "id": "stream-1",
        "created": 1,
        "model": "fake:free",
        "object": "chat.completion.chunk",
        "choices": [{"delta": delta, "index": 0, "finish_reason": reason}],
    }
    if usage:
        data.update(choices=[], usage=usage)
    return f"data: {json.dumps(data)}\n\n".encode()


class FakeStream(httpx.AsyncByteStream):
    def __init__(self, frames, *, stall=False):
        self.frames = frames
        self.stall = stall
        self.closed = False
        self.waiting = asyncio.Event()

    async def __aiter__(self):
        for item in self.frames:
            if isinstance(item, Exception):
                raise item
            yield item
        if self.stall:
            self.waiting.set()
            await asyncio.Event().wait()
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        self.closed = True


def configure(app, stream, timeout=5):
    settings = Settings(
        database_url="unused",
        openrouter_api_key="fake",
        openrouter_model="openrouter/free",
        openrouter_base_url="https://openrouter.ai/api/v1",
        llm_timeout=timeout,
    )
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        if isinstance(stream, httpx.Response):
            return stream
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=stream
        )

    async def http():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            yield client

    app.dependency_overrides[stream_http] = http
    app.dependency_overrides[get_settings] = lambda: settings
    return requests


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    result = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        result.append((fields["event"], json.loads(fields["data"])))
    return result


def test_stream_and_final_usage(app, client):
    usage = {"prompt_tokens": 4, "completion_tokens": 7, "total_tokens": 11, "cost": 0}
    stream = FakeStream(
        [
            frame(reasoning="private scratch text"),
            frame("Hello"),
            frame("\n\nevent: done"),
            frame(reason="stop"),
            frame(usage=usage),
        ]
    )
    requests = configure(app, stream)
    response = client.post(URL, json={"prompt": "Hi"})
    assert response.headers["x-accel-buffering"] == "no"
    assert "private scratch text" not in response.text
    [first, second, (event, metrics)] = events(response)
    assert first == ("delta", {"text": "Hello"})
    assert second == ("delta", {"text": "\n\nevent: done"})
    assert event == "done"
    assert metrics["model"] == "fake:free"
    assert metrics["finish_reason"] == "stop"
    assert 0 <= metrics["ttft_ms"] <= metrics["latency_ms"]
    for key, value in usage.items():
        assert metrics[key] == value
    [payload] = requests
    assert payload["model"] == "openrouter/free"
    assert payload["stream"] is True
    assert payload["stream_options"]["include_usage"] is True
    assert stream.closed


def test_missing_usage_is_unknown(app, client):
    configure(app, FakeStream([frame("OK", reason="stop")]))
    (kind, metrics) = events(client.post(URL, json={"prompt": "Hello"}))[-1]
    assert kind == "done"
    assert metrics["cost"] is metrics["total_tokens"] is None


@pytest.mark.parametrize(
    "frames,code",
    [
        ([frame("partial"), frame(reason="length")], "incomplete_answer"),
        ([frame(reason="stop", reasoning="hidden")], "incomplete_answer"),
        ([frame("partial"), httpx.ReadError("secret token")], "stream_failed"),
    ],
)
def test_no_replay_on_error(app, client, frames, code):
    requests = configure(app, FakeStream(frames))
    response = client.post(URL, json={"prompt": "test"})
    assert "secret token" not in response.text
    output = events(response)
    assert output[-1][0] == "error"
    assert output[-1][1]["code"] == code
    assert all(kind != "done" for kind, _ in output)
    assert len(requests) == 1


def test_timeout_closes_upstream(app, client):
    stream = FakeStream([frame("partial")], stall=True)
    configure(app, stream, timeout=0.3)
    [_, (kind, metrics)] = events(client.post(URL, json={"prompt": "test"}))
    assert (kind, metrics["code"]) == ("error", "timeout")
    assert stream.closed


def test_rate_limit(app, client):
    requests = configure(
        app, httpx.Response(429, json={"error": {"code": 429, "message": "private"}})
    )
    response = client.post(URL, json={"prompt": "test"})
    assert "private" not in response.text
    [(kind, metrics)] = events(response)
    assert (kind, metrics["code"]) == ("error", "rate_limited")
    assert len(requests) == 1


def test_invalid_request_and_configuration(app, client):
    requests = configure(app, FakeStream([]))
    assert client.post(URL, json={"prompt": "  "}).status_code == 422
    assert client.post(URL, json={"prompt": "x", "model": "other"}).status_code == 422
    app.dependency_overrides[get_settings] = lambda: Settings(
        database_url="unused", openrouter_api_key=None
    )
    assert client.post(URL, json={"prompt": "test"}).status_code == 503
    assert not requests


@pytest.mark.asyncio
async def test_disconnect_during_provider_wait(app):
    stream = FakeStream([frame("first")], stall=True)
    requests = configure(app, stream)
    first_sent = asyncio.Event()
    sent = []
    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {
                "type": "http.request",
                "body": b'{"prompt":"Test"}',
                "more_body": False,
            }
        await first_sent.wait()
        await stream.waiting.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            sent.append(message["body"])
            first_sent.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": URL,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=3)
    assert len(sent) == 1 and b"first" in sent[0]
    assert stream.closed
    assert len(requests) == 1
