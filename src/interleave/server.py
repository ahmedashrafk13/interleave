"""OpenAI-compatible HTTP API."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from typing import Any, Literal, TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from interleave.async_engine import AsyncEngine, EngineDead
from interleave.constrain import schema_to_regex
from interleave.engine import Engine, Output
from interleave.request import FinishReason, SamplingParams
from interleave.request import Request as EngineRequest
from interleave.scheduler import QueueFull

T = TypeVar("T")

# Accepted and ignored: they do not change what the model should output.
_HARMLESS = {"user", "metadata", "store", "service_tier", "safety_identifier"}


class JsonSchema(BaseModel):
    name: str = "schema"
    strict: bool | None = None
    schema_: dict[str, Any] = Field(alias="schema")


class ResponseFormat(BaseModel):
    type: Literal["text", "json_schema"]
    json_schema: JsonSchema | None = None


class StructuredOutputs(BaseModel):
    """The same extension field vLLM uses for non-JSON constraints."""

    model_config = ConfigDict(extra="forbid")
    regex: str


class StreamOptions(BaseModel):
    include_usage: bool = False


class GenerationBody(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    temperature: float = 1.0
    top_p: float = 1.0
    n: int = 1
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    response_format: ResponseFormat | None = None
    structured_outputs: StructuredOutputs | None = None
    # Extensions, named as in vLLM.
    ignore_eos: bool = False
    cache_salt: str | None = None

    def reject_unsupported(self) -> None:
        """Say no to parameters that would otherwise be dropped silently."""
        extra = self.model_extra or {}
        # Clients often send the default explicitly, which is harmless.
        unknown = [k for k, v in extra.items() if k not in _HARMLESS and v not in (None, 0, False)]
        if unknown:
            raise ValueError(f"unsupported parameters: {', '.join(sorted(unknown))}")


class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str | list[TextPart]

    def flatten(self) -> dict[str, str]:
        content = self.content
        if not isinstance(content, str):
            content = "".join(part.text for part in content)
        return {"role": self.role, "content": content}


class ChatBody(GenerationBody):
    messages: list[Message] = Field(min_length=1)
    max_completion_tokens: int | None = None
    max_tokens: int | None = None


class CompletionBody(GenerationBody):
    prompt: str | list[int]
    max_tokens: int = 16


def create_app(engine: Engine, model_name: str, default_max_tokens: int = 512) -> FastAPI:
    runner = AsyncEngine(engine)
    created = int(time.time())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        runner.start()
        yield
        await asyncio.to_thread(runner.stop)

    app = FastAPI(title="interleave", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0]
        where = ".".join(str(p) for p in first["loc"] if p != "body")
        return _error(400, f"{where}: {first['msg']}" if where else first["msg"])

    @app.exception_handler(HTTPException)
    async def on_http_error(_: Request, error: HTTPException) -> JSONResponse:
        return _error(error.status_code, str(error.detail), error.headers)

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if runner.alive else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(engine.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        names = [model_name, *engine.runner.adapters]
        data = [
            {"id": name, "object": "model", "created": created, "owned_by": "interleave"}
            for name in names
        ]
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat(body: ChatBody, http: Request) -> Response:
        limit = body.max_completion_tokens or body.max_tokens
        try:
            text = engine.tokenizer.render_chat([m.flatten() for m in body.messages])
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        prompt = engine.tokenizer.encode(text)
        if limit is None:
            room = engine.config.max_model_len - len(prompt)
            limit = max(1, min(default_max_tokens, room))
        return await respond(body, prompt, limit, _ChatFormat(model_name=body.model), http)

    @app.post("/v1/completions")
    async def completions(body: CompletionBody, http: Request) -> Response:
        prompt = (
            engine.tokenizer.encode(body.prompt) if isinstance(body.prompt, str) else body.prompt
        )
        return await respond(
            body, prompt, body.max_tokens, _TextFormat(model_name=body.model), http
        )

    async def respond(
        body: GenerationBody, prompt: list[int], limit: int, fmt: _Format, http: Request
    ) -> Response:
        if body.model != model_name and body.model not in engine.runner.adapters:
            raise HTTPException(404, f"model {body.model!r} does not exist")
        try:
            body.reject_unsupported()
            request = EngineRequest(
                id=fmt.id,
                prompt=prompt,
                params=await sampling_params(body, limit),
                adapter=None if body.model == model_name else body.model,
                cache_salt=body.cache_salt,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

        outputs = runner.stream(request)
        # Wait for the first output before choosing a status code, so that a refused request
        # gets an HTTP error and not a broken event stream.
        try:
            first = await _unless_disconnected(anext(outputs), http)
        except QueueFull as error:
            raise HTTPException(429, str(error), {"Retry-After": "1"}) from error
        except EngineDead as error:
            raise HTTPException(503, str(error)) from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except _Disconnected:
            await outputs.aclose()
            return Response(status_code=499)

        if body.stream:
            usage = body.stream_options is not None and body.stream_options.include_usage
            events = _sse(first, outputs, request, fmt, usage)
            return StreamingResponse(events, media_type="text/event-stream")

        texts = [""] * request.params.n
        reasons: list[FinishReason | None] = [None] * request.params.n
        completion_tokens = 0

        def collect(output: Output) -> None:
            nonlocal completion_tokens
            texts[output.index] += output.text
            reasons[output.index] = output.finish_reason
            completion_tokens += len(output.tokens)

        async def collect_rest() -> None:
            async for output in outputs:
                collect(output)

        collect(first)
        try:
            await _unless_disconnected(collect_rest(), http)
        except _Disconnected:
            await outputs.aclose()
            return Response(status_code=499)
        if FinishReason.ERROR in reasons:
            raise HTTPException(500, "the model failed while generating")
        return JSONResponse(
            {
                **fmt.envelope(fmt.full_object),
                "choices": [
                    fmt.full_choice(i, text, reason)
                    for i, (text, reason) in enumerate(zip(texts, reasons, strict=True))
                ],
                "usage": _usage(request, completion_tokens),
            }
        )

    async def sampling_params(body: GenerationBody, limit: int) -> SamplingParams:
        pattern = None
        if body.structured_outputs is not None:
            pattern = body.structured_outputs.regex
        if body.response_format is not None and body.response_format.type == "json_schema":
            if pattern is not None:
                raise ValueError("use either response_format or structured_outputs, not both")
            if body.response_format.json_schema is None:
                raise ValueError("response_format.json_schema is missing")
            pattern = schema_to_regex(body.response_format.json_schema.schema_)
        grammar = None
        if pattern is not None:
            # Compiling can take a while for large patterns; keep the event loop free.
            grammar = await asyncio.to_thread(engine.grammars.compile, pattern)
        stop = [body.stop] if isinstance(body.stop, str) else body.stop or []
        return SamplingParams(
            max_tokens=limit,
            temperature=body.temperature,
            top_p=body.top_p,
            seed=body.seed,
            stop=tuple(stop),
            ignore_eos=body.ignore_eos,
            n=body.n,
            grammar=grammar,
        )

    return app


class _Disconnected(Exception):
    pass


async def _unless_disconnected(work: Awaitable[T], http: Request) -> T:
    """Wait for `work`, checking now and then whether anyone is still waiting for the answer.

    Streaming responses notice a lost client when they write to it. A plain JSON response writes
    nothing until the end, so it has to ask.
    """

    async def gone() -> None:
        while not await http.is_disconnected():
            await asyncio.sleep(0.25)

    task, watcher = asyncio.ensure_future(work), asyncio.ensure_future(gone())
    try:
        await asyncio.wait([task, watcher], return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            raise _Disconnected
        return task.result()
    finally:
        task.cancel()
        watcher.cancel()
        await asyncio.wait([task, watcher])


class _Format:
    prefix: str
    full_object: str
    chunk_object: str

    def __init__(self, model_name: str) -> None:
        self.id = f"{self.prefix}-{uuid.uuid4().hex}"
        self.model = model_name
        self.created = int(time.time())

    def envelope(self, kind: str) -> dict[str, Any]:
        return {"id": self.id, "object": kind, "created": self.created, "model": self.model}

    def full_choice(self, index: int, text: str, reason: FinishReason | None) -> dict[str, Any]:
        raise NotImplementedError

    def delta(self, index: int, text: str, reason: FinishReason | None) -> dict[str, Any]:
        raise NotImplementedError

    def opening(self, index: int) -> dict[str, Any] | None:
        return None


class _ChatFormat(_Format):
    prefix = "chatcmpl"
    full_object = "chat.completion"
    chunk_object = "chat.completion.chunk"

    def full_choice(self, index: int, text: str, reason: FinishReason | None) -> dict[str, Any]:
        message = {"role": "assistant", "content": text, "refusal": None}
        return {"index": index, "message": message, "logprobs": None, "finish_reason": reason}

    def delta(self, index: int, text: str, reason: FinishReason | None) -> dict[str, Any]:
        delta = {"content": text} if text else {}
        return {"index": index, "delta": delta, "logprobs": None, "finish_reason": reason}

    def opening(self, index: int) -> dict[str, Any] | None:
        delta = {"role": "assistant", "content": ""}
        return {"index": index, "delta": delta, "logprobs": None, "finish_reason": None}


class _TextFormat(_Format):
    prefix = "cmpl"
    full_object = "text_completion"
    chunk_object = "text_completion"

    def full_choice(self, index: int, text: str, reason: FinishReason | None) -> dict[str, Any]:
        return {"index": index, "text": text, "logprobs": None, "finish_reason": reason}

    delta = full_choice


def _usage(request: EngineRequest, completion_tokens: int) -> dict[str, Any]:
    return {
        "prompt_tokens": len(request.prompt),
        "completion_tokens": completion_tokens,
        "total_tokens": len(request.prompt) + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": request.cached_tokens},
    }


async def _sse(
    first: Output,
    rest: AsyncGenerator[Output, None],
    request: EngineRequest,
    fmt: _Format,
    include_usage: bool,
) -> AsyncIterator[str]:
    def event(choices: list[dict[str, Any]], **extra: Any) -> str:
        body = {**fmt.envelope(fmt.chunk_object), "choices": choices, **extra}
        return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

    completion_tokens = 0
    opened: set[int] = set()
    output: Output | None = first
    try:
        while output is not None:
            completion_tokens += len(output.tokens)
            if output.finish_reason is FinishReason.ERROR:
                error = {"message": "the model failed while generating", "type": "server_error"}
                yield f"data: {json.dumps({'error': error})}\n\n"
                return
            if output.index not in opened:
                opened.add(output.index)
                opening = fmt.opening(output.index)
                if opening is not None:
                    yield event([opening])
            if output.text or output.finish_reason:
                yield event([fmt.delta(output.index, output.text, output.finish_reason)])
            output = await anext(rest, None)
        if include_usage:
            yield event([], usage=_usage(request, completion_tokens))
        yield "data: [DONE]\n\n"
    finally:
        await rest.aclose()


def _error(status: int, message: str, headers: Any = None) -> JSONResponse:
    kind = "server_error" if status >= 500 else "invalid_request_error"
    if status == 429:
        kind = "rate_limit_error"
    body = {"error": {"message": message, "type": kind, "param": None, "code": None}}
    return JSONResponse(body, status_code=status, headers=headers)
