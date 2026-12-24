"""End-to-end tests over a real socket, because disconnects cannot be faked convincingly."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import httpx
import openai
import pydantic
import pytest
import uvicorn

from interleave.engine import Engine
from interleave.server import create_app

CHAT = {"model": "tiny", "messages": [{"role": "user", "content": "hello"}], "seed": 1}


@contextmanager
def serve(engine: Engine) -> Iterator[httpx.Client]:
    config = uvicorn.Config(create_app(engine, "tiny"), port=0, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive()
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join()


@pytest.fixture
def client(make_engine) -> Iterator[httpx.Client]:
    with serve(make_engine()) as client:
        yield client


def events(response: httpx.Response) -> list[dict]:
    lines = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert lines.pop() == "[DONE]"
    return [json.loads(line) for line in lines]


def eventually(check, timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "condition was never met"
        time.sleep(0.02)


def test_chat_completion(client: httpx.Client) -> None:
    body = {**CHAT, "max_completion_tokens": 7, "ignore_eos": True}
    reply = client.post("/v1/chat/completions", json=body).raise_for_status().json()
    assert reply["object"] == "chat.completion" and reply["model"] == "tiny"
    (choice,) = reply["choices"]
    assert choice["message"]["role"] == "assistant"
    assert choice["finish_reason"] == "length"
    assert reply["usage"]["completion_tokens"] == 7
    assert reply["usage"]["prompt_tokens"] == len("|user\nhello|\n|assistant\n")


def test_streaming_gives_the_same_text(client: httpx.Client) -> None:
    body = {**CHAT, "max_tokens": 30, "n": 2, "ignore_eos": True}
    whole = client.post("/v1/chat/completions", json=body).raise_for_status().json()
    options = {"stream": True, "stream_options": {"include_usage": True}}
    with client.stream("POST", "/v1/chat/completions", json=body | options) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        *chunks, usage = events(response)
    texts, reasons = ["", ""], [None, None]
    for chunk in chunks:
        (choice,) = chunk["choices"]
        texts[choice["index"]] += choice["delta"].get("content", "")
        reasons[choice["index"]] = choice["finish_reason"]
    assert texts == [c["message"]["content"] for c in whole["choices"]]
    assert reasons == ["length", "length"]
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 60


def test_completions_accept_text_and_token_ids(client: httpx.Client) -> None:
    body = {"model": "tiny", "max_tokens": 5, "temperature": 0}
    a = client.post("/v1/completions", json=body | {"prompt": "ab"}).json()
    ids = client.post("/v1/completions", json=body | {"prompt": [64, 65]}).json()
    assert a["choices"][0]["text"] == ids["choices"][0]["text"]


def test_structured_output(client: httpx.Client) -> None:
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}, "n": {"enum": [1, 2]}},
        "required": ["ok", "n"],
    }
    formats = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
    reply = client.post("/v1/chat/completions", json=CHAT | {"response_format": formats}).json()
    value = json.loads(reply["choices"][0]["message"]["content"])
    assert isinstance(value["ok"], bool) and value["n"] in (1, 2)
    assert reply["choices"][0]["finish_reason"] == "stop"
    pattern = {"structured_outputs": {"regex": "(?:cat|dog)"}}
    reply = client.post("/v1/chat/completions", json=CHAT | pattern).json()
    assert reply["choices"][0]["message"]["content"] in ("cat", "dog")


@pytest.mark.parametrize(
    ("change", "status", "message"),
    [
        ({"model": "gpt"}, 404, "does not exist"),
        ({"messages": []}, 400, "messages"),
        ({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}, 400, "content"),
        ({"temperature": -1}, 400, "temperature"),
        ({"max_tokens": 100_000}, 400, "limit"),
        ({"tools": [{"type": "function"}]}, 400, "unsupported parameters: tools"),
        ({"structured_outputs": {"regex": "(?=a)"}}, 400, "regex"),
        (
            {"response_format": {"type": "json_schema", "json_schema": {"schema": {"minimum": 1}}}},
            400,
            "type",
        ),
    ],
)
def test_bad_requests_get_clear_errors(client, change, status, message) -> None:
    reply = client.post("/v1/chat/completions", json=CHAT | change)
    assert reply.status_code == status
    assert message in reply.json()["error"]["message"]


def test_adapters_are_listed_as_models(make_engine, tmp_path) -> None:
    from test_model import write_adapter

    with serve(make_engine({"extra": write_adapter(tmp_path / "x")})) as client:
        names = [m["id"] for m in client.get("/v1/models").json()["data"]]
        assert names == ["tiny", "extra"]
        body = CHAT | {"max_tokens": 12, "temperature": 0, "ignore_eos": True}
        base = client.post("/v1/chat/completions", json=body).json()
        tuned = client.post("/v1/chat/completions", json=body | {"model": "extra"}).json()
        assert base["choices"][0]["message"] != tuned["choices"][0]["message"]


def slow_down(engine: Engine, seconds: float = 0.02) -> None:
    step = engine.step

    def slower():
        time.sleep(seconds)
        return step()

    engine.step = slower  # type: ignore[method-assign]


@pytest.mark.parametrize("stream", [True, False])
def test_disconnect_cancels_generation(make_engine, stream: bool) -> None:
    engine = make_engine()
    slow_down(engine)
    allocator = engine.scheduler.allocator
    with serve(engine) as client:
        body = CHAT | {"max_tokens": 450, "ignore_eos": True, "stream": stream}
        if stream:
            with client.stream("POST", "/v1/chat/completions", json=body) as response:
                next(response.iter_lines())
                assert allocator.num_used > 0
        else:
            with pytest.raises(httpx.ReadTimeout):
                client.post("/v1/chat/completions", json=body, timeout=0.5)
        eventually(lambda: allocator.num_used == 0)
        text = client.get("/metrics").text
        assert 'interleave_requests_finished_total{reason="abort"} 1.0' in text
        # The server is still usable.
        client.post("/v1/chat/completions", json=CHAT | {"max_tokens": 1}).raise_for_status()


def test_full_queue_returns_429(make_engine) -> None:
    engine = make_engine(max_num_seqs=1, max_waiting=1)
    slow_down(engine)
    body = CHAT | {"max_tokens": 450, "ignore_eos": True, "stream": True}
    with serve(engine) as client, client.stream("POST", "/v1/chat/completions", json=body) as first:
        lines = first.iter_lines()  # dropping the iterator would close the connection
        next(lines)
        blocked = threading.Thread(
            target=lambda: client.post("/v1/chat/completions", json=CHAT | {"max_tokens": 1})
        )
        blocked.start()
        eventually(lambda: len(engine.scheduler.waiting) == 1)
        refused = client.post("/v1/chat/completions", json=CHAT)
        assert refused.status_code == 429
        assert refused.headers["retry-after"] == "1"
        first.close()
        blocked.join()


@pytest.mark.parametrize("stream", [True, False])
def test_model_failure_is_reported_and_survived(make_engine, stream: bool) -> None:
    engine = make_engine()
    run, calls = engine.runner.run, 0

    def flaky(plan):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("CUDA out of memory")
        return run(plan)

    engine.runner.run = flaky  # type: ignore[method-assign]
    with serve(engine) as client:
        body = CHAT | {"max_tokens": 20, "ignore_eos": True, "stream": stream}
        reply = client.post("/v1/chat/completions", json=body)
        if stream:
            last = [line for line in reply.text.splitlines() if line][-1]
            assert json.loads(last.removeprefix("data: "))["error"]["type"] == "server_error"
        else:
            assert reply.status_code == 500
            assert reply.json()["error"]["type"] == "server_error"
        assert engine.scheduler.allocator.num_used == 0
        client.post("/v1/chat/completions", json=body).raise_for_status()
        assert client.get("/health").status_code == 200


def test_metrics(client: httpx.Client) -> None:
    body = CHAT | {"max_tokens": 9, "ignore_eos": True}
    for _ in range(2):
        client.post("/v1/chat/completions", json=body).raise_for_status()
    lines = client.get("/metrics").text.splitlines()
    values = dict(line.rsplit(" ", 1) for line in lines if not line.startswith("#"))
    assert float(values["interleave_generated_tokens_total"]) == 18
    assert float(values["interleave_time_to_first_token_seconds_count"]) == 2
    assert float(values["interleave_inter_token_latency_seconds_count"]) == 16
    assert float(values["interleave_kv_blocks_total"]) == 256
    assert float(values["interleave_kv_blocks_used"]) == 0
    assert float(values["interleave_requests_waiting"]) == 0
    assert float(values["interleave_prefix_cache_hit_tokens_total"]) > 0


def test_official_openai_client(client: httpx.Client) -> None:
    """The point of the API is that existing clients work, so ask one."""

    class Verdict(pydantic.BaseModel):
        ok: bool
        level: Literal["low", "high"]
        note: str | None = pydantic.Field(max_length=5)

    api = openai.OpenAI(base_url=f"{client.base_url}/v1", api_key="unused", max_retries=0)
    messages = [{"role": "user", "content": "hello"}]
    common = {"model": "tiny", "messages": messages, "seed": 3}

    parsed = api.chat.completions.parse(**common, response_format=Verdict)
    assert isinstance(parsed.choices[0].message.parsed, Verdict)

    whole = api.chat.completions.create(**common, max_completion_tokens=20)
    parts = api.chat.completions.create(**common, max_completion_tokens=20, stream=True)
    text = "".join(chunk.choices[0].delta.content or "" for chunk in parts)
    assert text == whole.choices[0].message.content

    with pytest.raises(openai.NotFoundError):
        api.chat.completions.create(**common | {"model": "other"})
    with pytest.raises(openai.BadRequestError, match="logprobs"):
        api.chat.completions.create(**common, logprobs=True)
