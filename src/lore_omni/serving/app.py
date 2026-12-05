"""The ``lore-omni serve`` application: one :class:`LoReOmniEngine`, three surfaces.

=====================================  ==============================================================
``WS   /v1/video/chat/stream``         vLLM-Omni's streaming video protocol over LoRe sessions
                                       (:mod:`.stream`)
``POST /v1/chat/completions``          OpenAI chat completions on the same engine, untagged: the
                                       stock vLLM path, co-scheduled with the LoRe sessions
``GET  /v1/models``                    the served model
``GET  /health``                       liveness plus the Stage-0 LoRe runtime status
``GET  /v1/lore/sessions``             live sessions and the worker runtime summary
``GET  /v1/lore/sessions/{id}/stats``  worker ledger, segmentation and write-latency telemetry
``DELETE /v1/lore/sessions/{id}``      force-close a session (its WebSocket is told and closed)
=====================================  ==============================================================

The app is composed on FastAPI directly rather than on vLLM-Omni's
``api_server`` (whose state initialization is private and pipeline-specific);
only the public engine client API is used. The engine is created in the app
lifespan and shut down after every session has been closed.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .stream import LoReVideoStreamHandler, SessionRegistry, StreamSettings

if TYPE_CHECKING:
    from .engine import LoReOmniEngine

__all__ = ["ChatCompletionRequest", "ServerSettings", "create_app"]

logger = logging.getLogger(__name__)

EngineFactory = Callable[[], Awaitable["LoReOmniEngine"]]


@dataclass(frozen=True)
class ServerSettings:
    served_model_name: str | None = None
    """Name reported by ``/v1/models`` and accepted in ``model`` fields (default: the model path)."""
    stream: StreamSettings = field(default_factory=StreamSettings)
    rpc_timeout: float = 30.0


# ---------------------------------------------------------------------------------- OpenAI chat


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Literal["system", "user", "assistant"]
    content: str | list[dict[str, Any]] | None = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    """The subset of OpenAI chat completions a stock vLLM request can honour (other fields are ignored)."""

    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    temperature: float | None = Field(None, ge=0.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    top_k: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    n: Literal[1] = 1
    stream: bool = False
    stream_options: StreamOptions | None = None

    def sampling_params(self) -> Any:
        from vllm import SamplingParams

        fields = self.model_dump(
            include={
                "temperature",
                "top_p",
                "top_k",
                "seed",
                "stop",
                "presence_penalty",
                "frequency_penalty",
                "repetition_penalty",
            },
            exclude_none=True,
        )
        return SamplingParams(max_tokens=self.max_completion_tokens or self.max_tokens or 256, **fields)


class RequestError(ValueError):
    """A client error reported with HTTP 400."""


def _decode_data_url(url: str) -> Any:
    from PIL import Image

    if not url.startswith("data:") or ";base64," not in url:
        raise RequestError("image_url must be a base64 data: URL (the server does not fetch remote media)")
    try:
        raw = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB")
    except (binascii.Error, ValueError, OSError) as exc:
        raise RequestError(f"undecodable image_url: {exc}") from None


def render_chat_prompt(tokenizer: Any, messages: list[ChatMessage]) -> dict[str, Any]:
    """A vLLM prompt from OpenAI messages (text, and images as base64 ``data:`` URLs)."""
    rendered: list[dict[str, Any]] = []
    images: list[Any] = []
    for message in messages:
        if message.content is None or isinstance(message.content, str):
            rendered.append({"role": message.role, "content": message.content or ""})
            continue
        parts: list[dict[str, Any]] = []
        for part in message.content:
            kind = part.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": str(part.get("text", ""))})
            elif kind == "image_url":
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else image_url
                images.append(_decode_data_url(str(url)))
                parts.append({"type": "image"})
            else:
                raise RequestError(f"unsupported content part type {kind!r} (text and image_url are)")
        rendered.append({"role": message.role, "content": parts})
    text = tokenizer.apply_chat_template(rendered, tokenize=False, add_generation_prompt=True)
    prompt: dict[str, Any] = {"prompt": text}
    if images:
        prompt["multi_modal_data"] = {"image": images if len(images) > 1 else images[0]}
    return prompt


def _openai_error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


def _usage(output: Any, completion: Any) -> dict[str, int]:
    prompt_tokens = len(getattr(output, "prompt_token_ids", None) or [])
    completion_tokens = len(completion.token_ids)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


# ---------------------------------------------------------------------------------- application


def _state(request: Request | WebSocket) -> Any:
    return request.app.state


router = APIRouter()


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    state = _state(request)
    try:
        runtime = await asyncio.wait_for(state.engine.runtime_stats(), timeout=state.settings.rpc_timeout)
    except Exception as exc:
        logger.warning("health check failed: %s", exc)
        return JSONResponse({"status": "unhealthy", "error": str(exc)}, status_code=503)
    return JSONResponse(
        {
            "status": "ok",
            "model": state.model_name,
            "lore": {
                "enabled": runtime["enabled"],
                "disabled_reason": runtime.get("disabled_reason"),
                "active_sessions": len(runtime["sessions"]),
                "active_requests": runtime["active_requests"],
                "active_queries": runtime.get("active_queries", 0),
                "answer_kv_bytes": runtime.get("answer_kv_bytes", 0),
            },
            "streams": len(state.registry),
        }
    )


@router.get("/v1/models")
async def models(request: Request) -> dict[str, Any]:
    state = _state(request)
    return {
        "object": "list",
        "data": [
            {"id": state.model_name, "object": "model", "created": state.started, "owned_by": "lore-omni"}
        ],
    }


@router.get("/v1/lore/sessions")
async def list_sessions(request: Request) -> dict[str, Any]:
    state = _state(request)
    runtime = await asyncio.wait_for(state.engine.runtime_stats(), timeout=state.settings.rpc_timeout)
    return {"sessions": [stream.describe() for stream in state.registry], "runtime": runtime}


@router.get("/v1/lore/sessions/{session_id}/stats", response_model=None)
async def session_stats(session_id: str, request: Request) -> dict[str, Any] | JSONResponse:
    stream = _state(request).registry.get(session_id)
    if stream is None:
        return _openai_error(404, f"no live LoRe session {session_id!r}", "not_found_error")
    try:
        return await stream.stats()
    except (KeyError, RuntimeError) as exc:  # closed while we asked
        return _openai_error(404, f"LoRe session {session_id!r} is closed: {exc}", "not_found_error")


@router.delete("/v1/lore/sessions/{session_id}", response_model=None)
async def delete_session(session_id: str, request: Request) -> dict[str, Any] | JSONResponse:
    stream = _state(request).registry.get(session_id)
    if stream is None:
        return _openai_error(404, f"no live LoRe session {session_id!r}", "not_found_error")
    closed = await stream.terminate(f"closed via DELETE /v1/lore/sessions/{session_id}")
    return {"session_id": session_id, "closed": True, **closed}


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
    state = _state(request)
    try:
        body = ChatCompletionRequest.model_validate(await request.json())
    except json.JSONDecodeError:
        return _openai_error(400, "request body is not valid JSON")
    except ValidationError as exc:
        return _openai_error(400, f"invalid request: {exc.errors(include_url=False)}")
    if body.model not in (None, state.model_name, state.engine.model):
        return _openai_error(404, f"the model {body.model!r} does not exist", "not_found_error")
    try:
        prompt = render_chat_prompt(state.engine.prompts.tokenizer, body.messages)
        params = body.sampling_params()
    except (RequestError, ValueError, TypeError) as exc:
        return _openai_error(400, str(exc))
    request_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    outputs = state.engine.generate(prompt, params, request_id=request_id)
    if body.stream:
        include_usage = bool(body.stream_options and body.stream_options.include_usage)
        return StreamingResponse(
            _sse(outputs, request_id, created, state.model_name, include_usage),
            media_type="text/event-stream",
        )

    from .engine import request_output

    final = None
    try:
        async for output in outputs:
            final = request_output(output)
    except ValueError as exc:  # rejected by vLLM's input processing (prompt too long, ...)
        return _openai_error(400, str(exc))
    if final is None:
        return _openai_error(500, "the engine returned no output", "server_error")
    completion = final.outputs[0]
    return JSONResponse(
        {
            "id": request_id,
            "object": "chat.completion",
            "created": created,
            "model": state.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": completion.text},
                    "finish_reason": completion.finish_reason,
                }
            ],
            "usage": _usage(final, completion),
        }
    )


async def _sse(
    outputs: AsyncIterator[Any], request_id: str, created: int, model: str, include_usage: bool
) -> AsyncIterator[str]:
    from .engine import request_output

    def chunk(delta: dict[str, Any], finish_reason: str | None) -> str:
        body = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(body)}\n\n"

    sent, final = "", None
    yield chunk({"role": "assistant", "content": ""}, None)
    try:
        async for output in outputs:
            final = request_output(output)
            completion = final.outputs[0]
            delta, sent = completion.text[len(sent) :], completion.text
            if delta or completion.finish_reason:
                yield chunk({"content": delta} if delta else {}, completion.finish_reason)
    except ValueError as exc:
        yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'invalid_request_error'}})}\n\n"
    if include_usage and final is not None:
        usage = {"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model}
        yield f"data: {json.dumps({**usage, 'choices': [], 'usage': _usage(final, final.outputs[0])})}\n\n"
    yield "data: [DONE]\n\n"


def create_app(engine_factory: EngineFactory, settings: ServerSettings | None = None) -> FastAPI:
    """The server application; ``engine_factory`` is awaited at startup (tests pass a fake engine)."""
    settings = settings or ServerSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = await engine_factory()
        registry = SessionRegistry(settings.stream.max_sessions)
        state = app.state
        state.engine, state.registry, state.settings = engine, registry, settings
        state.model_name = settings.served_model_name or engine.model
        state.started = int(time.time())
        state.stream_handler = LoReVideoStreamHandler(engine, registry, settings.stream)
        logger.info("lore-omni serving %s", state.model_name)
        try:
            yield
        finally:
            await registry.close_all("server shutdown")
            engine.shutdown()
            logger.info("lore-omni engine shut down")

    from .. import __version__

    app = FastAPI(title="lore-omni", version=__version__, lifespan=lifespan)
    app.include_router(router)

    @app.websocket("/v1/video/chat/stream")
    async def video_chat_stream(websocket: WebSocket) -> None:
        await websocket.app.state.stream_handler.handle_session(websocket)

    return app
