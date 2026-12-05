"""``WS /v1/video/chat/stream``: vLLM-Omni's streaming video protocol over LoRe sessions.

The message vocabulary is vLLM-Omni's (``vllm_omni.entrypoints.openai.video_stream_base``);
frames go into a :class:`~.engine.LoReVideoSession` instead of a bounded frame
buffer, so a question sees the whole stream through LoRe memory::

    Client -> Server
      {"type": "session.config", "policy": "lore", "window_pages": 12, ..., "resize_max_edge": 448}
      {"type": "video.frame", "data": "<base64 JPEG/PNG>", "frame_id": "f7", "pts_ms": 14000}
      {"type": "video.query", "text": "...", "max_tokens": 64, "query_id": "q1"}  # interrupts the active query
      {"type": "ping"}
      {"type": "video.done"}

    Server -> Client
      {"type": "session.ready", "session_id": "...", "spec": {...}, "frame": {...}, "ignored_fields": [...]}
      {"type": "video.frame.ack", "frame_id": "f7", "pts_ms": 14000, "accepted": true, "committed_unit": true,
       "num_pages": 7, "segments": 2, "compression_ratio": 5.7, "gpu_bytes": ..., "cpu_bytes": ..., ...}
      {"type": "response.start", "op_id": "query-9"}
      {"type": "response.text.delta", "op_id": "query-9", "delta": "..."}
      {"type": "response.text.done", "op_id": "query-9", "status": "completed" | "interrupted",
       "text": "...", "receipt": {...}, "latency_s": ..., "first_token_s": ...}
      {"type": "pong"}
      {"type": "session.done", "stats": {...}}
      {"type": "error", "message": "...", ["frame_id" | "op_id" | "query_id": ...]}

``op_id`` names the worker's retrieval receipt; the optional, client-chosen
``query_id`` is echoed on every ``response.*`` and ``error`` message of its query
(including validation errors, which have no ``op_id``).

Frame and query errors (undecodable image, non-increasing PTS, bad sampling
parameters) are reported with their ``frame_id`` / ``op_id`` and the session goes
on; protocol and engine failures end it. However a session ends — ``video.done``,
disconnect, idle timeout, ``DELETE /v1/lore/sessions/{id}``, server shutdown or an
error — its question is aborted and :meth:`LoReVideoSession.close` runs, so the
Stage-0 worker keeps no session state or answer cache behind.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from .frames import MAX_PTS_S, UNIT_TEXT_TOKENS, FrameFitter
from .protocol import SessionSpec

if TYPE_CHECKING:
    from .engine import AnswerStream, LoReOmniEngine, LoReVideoSession

__all__ = [
    "LoReStreamConfig",
    "LoReVideoStreamHandler",
    "SessionRegistry",
    "StreamSession",
    "StreamSettings",
    "VideoQuery",
]

logger = logging.getLogger(__name__)

UPSTREAM_ONLY_FIELDS = frozenset(
    {
        "num_frames",
        "num_sample_frames",
        "max_frames",
        "system_prompt",
        "use_audio_in_video",
        "sampling_params_list",
        "enable_frame_filter",
        "evs_enabled",
        "frame_filter_threshold",
        "evs_threshold",
    }
)
"""vLLM-Omni frame-buffer settings that have no meaning for a LoRe session: accepted, ignored, reported."""

_MAX_QUEUE = 64


class LoReStreamConfig(BaseModel):
    """The ``session.config`` message: a :class:`SessionSpec` plus transport options."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    modalities: list[Literal["text"]] = Field(default_factory=lambda: ["text"])
    policy: Literal["lore", "exact_archive", "window_only"] = "lore"
    window_pages: int = Field(12, ge=1, le=4096)
    max_page_tokens: int = Field(128, gt=UNIT_TEXT_TOKENS, le=16384)
    archive_device: Literal["cpu", "cuda"] = "cpu"
    key_rank: int = Field(8, ge=1, le=512)
    value_rank: int = Field(16, ge=1, le=512)
    excess_threshold: float = Field(0.08, ge=0.0)
    drift_threshold: float = Field(0.10, ge=0.0)
    top_k: int = Field(32, ge=1, le=4096)
    token_budget: int | None = Field(None, ge=1)
    resize_max_edge: int | None = Field(None, ge=16, le=8192)
    """Cap on the longest frame edge before fitting the page budget (``None``: the budget alone decides)."""
    max_tokens: int = Field(64, ge=1, le=8192)
    """Default ``max_tokens`` of the session's queries."""

    @classmethod
    def from_message(
        cls, message: Mapping[str, Any], defaults: Mapping[str, Any]
    ) -> tuple[LoReStreamConfig, list[str]]:
        fields = {k: v for k, v in message.items() if k != "type"}
        ignored = sorted(UPSTREAM_ONLY_FIELDS & fields.keys())
        for name in ignored:
            del fields[name]
        return cls.model_validate({**defaults, **fields}), ignored

    def spec(self, **extras: Any) -> SessionSpec:
        return SessionSpec(
            policy=self.policy,
            window_pages=self.window_pages,
            max_page_tokens=self.max_page_tokens,
            archive_device=self.archive_device,
            key_rank=self.key_rank,
            value_rank=self.value_rank,
            excess_threshold=self.excess_threshold,
            drift_threshold=self.drift_threshold,
            top_k=self.top_k,
            token_budget=self.token_budget,
            extras=extras,
        )


class VideoQuery(BaseModel):
    """The ``video.query`` message."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["video.query"] = "video.query"
    query_id: str | None = Field(None, max_length=256)
    text: str = Field(min_length=1, max_length=65536)
    max_tokens: int | None = Field(None, ge=1, le=8192)
    temperature: float | None = Field(None, ge=0.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    top_k: int | None = None
    seed: int | None = None
    stop: list[str] | str | None = None

    def sampling(self) -> dict[str, Any]:
        return self.model_dump(exclude={"type", "query_id", "text", "max_tokens"}, exclude_none=True)


@dataclass(frozen=True)
class StreamSettings:
    """Server-wide policy of the streaming endpoint."""

    session_defaults: Mapping[str, Any] = field(default_factory=dict)
    """``session.config`` defaults (CLI ``--default-policy``, ``--window-pages``, ...)."""
    max_sessions: int = 8
    idle_timeout: float = 600.0
    config_timeout: float = 30.0
    max_frame_bytes: int = 16 * 2**20
    """Largest base64 frame payload."""


class FrameError(ValueError):
    """A rejected frame; the session continues."""


class _Outbox:
    """Serialized sends (the frame loop and the answer task share one socket); never raises."""

    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.open = True
        self._lock = asyncio.Lock()

    async def send(self, message: dict[str, Any]) -> bool:
        if not self.open:
            return False
        async with self._lock:
            try:
                await self.websocket.send_text(json.dumps(message, separators=(",", ":"), allow_nan=False))
            except (WebSocketDisconnect, RuntimeError, OSError):
                self.open = False
        return self.open

    async def error(self, message: str, **context: Any) -> None:
        await self.send({"type": "error", "message": message, **context})

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.open and self.websocket.application_state is WebSocketState.CONNECTED:
            with contextlib.suppress(Exception):
                await self.websocket.close(code, reason)
        self.open = False


def _finite(value: float | None) -> float | None:
    return value if value is None or math.isfinite(value) else None


class StreamSession:
    """Server-side state of one WebSocket stream around its :class:`LoReVideoSession`."""

    def __init__(
        self,
        session: LoReVideoSession,
        config: LoReStreamConfig,
        fitter: FrameFitter,
        outbox: _Outbox,
        *,
        client: str,
        max_frame_bytes: int,
    ) -> None:
        self.session = session
        self.session_id = session.session_id
        self.config = config
        self.fitter = fitter
        self.outbox = outbox
        self.client = client
        self.max_frame_bytes = max_frame_bytes
        self.created_at = time.time()
        self._clock = time.monotonic()
        self.frames_received = 0
        self.frames_rejected = 0
        self.units_committed = 0
        self.queries = 0
        self.frame_shape: tuple[int, int] | None = None
        self.summary: dict[str, Any] = {}
        self._ingest_ms = 0.0
        self._query: tuple[asyncio.Task[None], AnswerStream, dict[str, Any]] | None = None
        self.task: asyncio.Task[str] | None = None
        """The task serving this session's messages; cancelled by :meth:`terminate`."""
        self.terminated: str | None = None
        self._closing: asyncio.Task[dict[str, Any]] | None = None

    # ------------------------------------------------------------------ frames
    def _decode_message(self, message: Mapping[str, Any]) -> tuple[bytes, float]:
        data = message.get("data")
        if not isinstance(data, str) or not data:
            raise FrameError("video.frame needs base64 image 'data'")
        if len(data) > self.max_frame_bytes:
            raise FrameError(f"frame payload exceeds {self.max_frame_bytes} bytes")
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise FrameError("frame 'data' is not valid base64") from None
        pts_ms = message.get("pts_ms")
        if pts_ms is None:
            pts_ms = (time.monotonic() - self._clock) * 1e3
        elif isinstance(pts_ms, bool) or not isinstance(pts_ms, int | float) or not math.isfinite(pts_ms):
            raise FrameError("'pts_ms' must be a finite number of milliseconds")
        if pts_ms >= MAX_PTS_S * 1e3:
            raise FrameError(
                f"'pts_ms' must stay below {MAX_PTS_S * 1e3:.0f} (the unit token budget assumes it)"
            )
        return raw, float(pts_ms)

    async def ingest(self, message: Mapping[str, Any]) -> None:
        frame_id = message.get("frame_id")
        started = time.perf_counter()
        self.frames_received += 1
        try:
            raw, pts_ms = self._decode_message(message)
            try:
                rgb = await asyncio.to_thread(self.fitter, raw)
            except Exception as exc:
                raise FrameError(f"cannot decode frame image: {exc}") from None
            try:
                committed = await self.session.push_frame(rgb, pts_ms / 1e3)
            except ValueError as exc:  # shape change, non-increasing PTS
                raise FrameError(str(exc)) from None
        except FrameError as exc:
            self.frames_rejected += 1
            await self.outbox.error(str(exc), frame_id=frame_id)
            return
        self.frame_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
        if committed:
            self.units_committed += 1
            self.summary = await self.session.summary()
        ingest_ms = (time.perf_counter() - started) * 1e3
        self._ingest_ms += ingest_ms
        summary = self.summary
        await self.outbox.send(
            {
                "type": "video.frame.ack",
                "frame_id": frame_id,
                "pts_ms": pts_ms,
                "accepted": True,
                "committed_unit": committed,
                "num_pages": summary.get("num_pages", 0),
                "window_pages": summary.get("window_pages", 0),
                "archived_pages": summary.get("archived_pages", 0),
                "segments": summary.get("segments", 0),
                "compression_ratio": _finite(summary.get("compression_ratio")),
                "gpu_bytes": summary.get("gpu_bytes", 0),
                "cpu_bytes": summary.get("cpu_bytes", 0),
                "frame_size": list(self.frame_shape),
                "ingest_ms": round(ingest_ms, 3),
            }
        )

    # ------------------------------------------------------------------ queries
    async def start_query(self, message: Mapping[str, Any]) -> None:
        query_id = message.get("query_id")
        tags: dict[str, Any] = {"query_id": query_id} if isinstance(query_id, str) else {}
        try:
            query = VideoQuery.model_validate(message)
        except ValidationError as exc:
            await self.outbox.error(f"invalid video.query: {_errors(exc)}", **tags)
            return
        await self.cancel_query(notify=True)  # vLLM-Omni semantics: a new query interrupts the active one
        try:
            stream = self.session.ask(
                query.text, max_tokens=query.max_tokens or self.config.max_tokens, **query.sampling()
            )
        except (ValueError, TypeError) as exc:
            await self.outbox.error(f"invalid video.query: {exc}", **tags)
            return
        self.queries += 1
        tags = {"op_id": stream.op_id, **tags}
        task = asyncio.create_task(self._answer(stream, tags), name=f"lore-answer-{stream.op_id}")
        self._query = (task, stream, tags)

    async def _answer(self, stream: AnswerStream, tags: dict[str, Any]) -> None:
        await self.outbox.send({"type": "response.start", **tags})
        try:
            async for delta in stream:
                await self.outbox.send({"type": "response.text.delta", **tags, "delta": delta})
            answer = await stream
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LoRe session %s: query %s failed: %s", self.session_id, stream.op_id, exc)
            await self.outbox.error(f"query failed: {exc}", **tags)
            return
        await self.outbox.send(
            {
                "type": "response.text.done",
                **tags,
                "status": "completed",
                "text": answer.text,
                "num_tokens": len(answer.token_ids),
                "receipt": answer.receipt,
                "latency_s": answer.latency_s,
                "first_token_s": answer.first_token_s,
                "provisional_pts_ms": None
                if answer.provisional_pts is None
                else answer.provisional_pts * 1e3,
            }
        )

    async def cancel_query(self, *, notify: bool) -> None:
        """Abort the active question (vLLM aborts the request; the worker frees its answer cache)."""
        if self._query is None:
            return
        task, stream, tags = self._query
        self._query = None
        interrupted = not task.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await stream.aclose()
        if interrupted and notify:
            await self.outbox.send(
                {"type": "response.text.done", **tags, "status": "interrupted", "text": stream.text}
            )

    async def wait_query(self) -> None:
        if self._query is not None:
            await asyncio.gather(self._query[0], return_exceptions=True)

    @property
    def query_active(self) -> bool:
        return self._query is not None and not self._query[0].done()

    # ------------------------------------------------------------------ telemetry and lifecycle
    def counters(self) -> dict[str, Any]:
        accepted = self.frames_received - self.frames_rejected
        return {
            "session_id": self.session_id,
            "client": self.client,
            "created_at": self.created_at,
            "uptime_s": time.monotonic() - self._clock,
            "frames_received": self.frames_received,
            "frames_rejected": self.frames_rejected,
            "units_committed": self.units_committed,
            "frame_size": None if self.frame_shape is None else list(self.frame_shape),
            "mean_frame_ingest_ms": self._ingest_ms / accepted if accepted else None,
            "queries": self.queries,
            "query_active": self.query_active,
            "resize_max_edge": self.config.resize_max_edge,
        }

    def describe(self) -> dict[str, Any]:
        return {**self.counters(), "spec": self.session.spec.to_dict(), "memory": self.summary}

    async def stats(self) -> dict[str, Any]:
        """Worker statistics (ledger, segmentation, write latency) plus the server counters."""
        return {**await self.session.stats(), "server": self.counters()}

    async def close(self) -> dict[str, Any]:
        """Abort the question, then close the worker session.

        Runs once, in a task of its own: every caller (``video.done``, ``DELETE``,
        disconnect cleanup, shutdown) returns only once the worker session is gone,
        and a caller being cancelled does not interrupt the close.
        """
        if self._closing is None:
            self._closing = asyncio.create_task(self._close(), name=f"lore-close-{self.session_id}")
        return await asyncio.shield(self._closing)

    async def _close(self) -> dict[str, Any]:
        await self.cancel_query(notify=False)
        return await self.session.close()

    async def terminate(self, reason: str) -> dict[str, Any]:
        """End the stream from outside (``DELETE``, shutdown); returns the close result."""
        if self.terminated is None:
            self.terminated = reason
        if self.task is not None and not self.task.done():
            self.task.cancel()
        return await self.close()


def _errors(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'message'}: {e['msg']}" for e in exc.errors())


class SessionRegistry:
    """Live WebSocket sessions of one server."""

    def __init__(self, max_sessions: int) -> None:
        self.max_sessions = max_sessions
        self._sessions: dict[str, StreamSession] = {}
        self._opening = 0

    def __len__(self) -> int:
        return len(self._sessions)

    def __iter__(self):
        return iter(list(self._sessions.values()))

    def get(self, session_id: str) -> StreamSession | None:
        return self._sessions.get(session_id)

    @contextlib.contextmanager
    def reserve(self):
        """A capacity slot for a session being opened (raises ``RuntimeError`` when full)."""
        if len(self._sessions) + self._opening >= self.max_sessions:
            raise RuntimeError(f"server at capacity ({self.max_sessions} LoRe sessions)")
        self._opening += 1
        try:
            yield
        finally:
            self._opening -= 1

    def add(self, stream: StreamSession) -> None:
        self._sessions[stream.session_id] = stream

    def remove(self, stream: StreamSession) -> None:
        if self._sessions.get(stream.session_id) is stream:
            del self._sessions[stream.session_id]

    async def close_all(self, reason: str) -> None:
        await asyncio.gather(*(s.terminate(reason) for s in self), return_exceptions=True)


class LoReVideoStreamHandler:
    """Serves ``WS /v1/video/chat/stream`` (one :meth:`handle_session` per connection)."""

    def __init__(self, engine: LoReOmniEngine, registry: SessionRegistry, settings: StreamSettings) -> None:
        self.engine = engine
        self.registry = registry
        self.settings = settings
        self._releases: set[asyncio.Task[None]] = set()

    async def handle_session(self, websocket: WebSocket) -> None:
        await websocket.accept()
        outbox = _Outbox(websocket)
        try:
            opened = await self._open(websocket, outbox)
        except WebSocketDisconnect:
            return
        if opened is None:
            await outbox.close(1008)
            return
        stream, ignored = opened
        try:
            await self._run(websocket, stream, ignored)
        finally:
            # Release in a task of its own: if the connection task was cancelled (possibly repeatedly, as
            # under an anyio cancel scope), the release still runs to completion.
            cleanup = asyncio.create_task(self._release(stream), name=f"lore-release-{stream.session_id}")
            self._releases.add(cleanup)
            cleanup.add_done_callback(self._releases.discard)
            await asyncio.shield(cleanup)

    async def _release(self, stream: StreamSession) -> None:
        try:
            if stream.task is not None and not stream.task.done():
                stream.task.cancel()
                await asyncio.gather(stream.task, return_exceptions=True)
            await stream.close()
        except Exception:
            logger.exception("LoRe stream %s: release failed", stream.session_id)
        finally:
            self.registry.remove(stream)
            logger.info("LoRe stream %s ended (%s)", stream.session_id, stream.terminated or "client")

    async def _open(self, websocket: WebSocket, outbox: _Outbox) -> tuple[StreamSession, list[str]] | None:
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=self.settings.config_timeout)
        except TimeoutError:
            await outbox.error("Timeout waiting for session.config")
            return None
        except KeyError:
            await outbox.error("Expected a JSON text message")
            return None
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            await outbox.error("Invalid JSON in session.config")
            return None
        if not isinstance(message, dict) or message.get("type") != "session.config":
            got = message.get("type") if isinstance(message, dict) else type(message).__name__
            await outbox.error(f"Expected session.config, got: {got}")
            return None
        try:
            config, ignored = LoReStreamConfig.from_message(message, self.settings.session_defaults)
            fitter = FrameFitter.for_page(
                alignment=self.engine.vision_alignment,
                max_page_tokens=config.max_page_tokens,
                max_edge=config.resize_max_edge,
            )
            spec = config.spec(transport="websocket", resize_max_edge=config.resize_max_edge)
        except ValidationError as exc:
            await outbox.error(f"Invalid session config: {_errors(exc)}")
            return None
        except ValueError as exc:
            await outbox.error(f"Invalid session config: {exc}")
            return None
        try:
            with self.registry.reserve():
                session = await self.engine.open_session(spec)
                client = f"{websocket.client.host}:{websocket.client.port}" if websocket.client else "?"
                stream = StreamSession(
                    session,
                    config,
                    fitter,
                    outbox,
                    client=client,
                    max_frame_bytes=self.settings.max_frame_bytes,
                )
                self.registry.add(stream)
        except Exception as exc:
            logger.warning("LoRe stream: cannot open a session: %s", exc)
            await outbox.error(f"Cannot open a LoRe session: {exc}")
            return None
        try:
            stream.summary = await session.summary()
        except BaseException:
            await asyncio.shield(stream.close())
            self.registry.remove(stream)
            raise
        logger.info("LoRe stream %s opened for %s: %s", stream.session_id, stream.client, spec.to_dict())
        return stream, ignored

    async def _run(self, websocket: WebSocket, stream: StreamSession, ignored: list[str]) -> None:
        outbox = stream.outbox
        await outbox.send(
            {
                "type": "session.ready",
                "session_id": stream.session_id,
                "model": self.engine.model,
                "spec": stream.session.spec.to_dict(),
                "frame": {
                    "alignment": stream.fitter.alignment,
                    "max_vision_tokens": stream.fitter.max_tokens,
                    "resize_max_edge": stream.config.resize_max_edge,
                },
                "max_tokens": stream.config.max_tokens,
                "ignored_fields": ignored,
            }
        )
        stream.task = asyncio.create_task(
            self._serve(websocket, stream), name=f"lore-stream-{stream.session_id}"
        )
        await asyncio.wait({stream.task})
        if stream.task.cancelled():
            await outbox.error(f"Session closed by the server: {stream.terminated or 'cancelled'}")
            await outbox.close(1001 if stream.terminated == "server shutdown" else 1000)
        elif (exc := stream.task.exception()) is not None:
            logger.error("LoRe stream %s failed", stream.session_id, exc_info=exc)
            await outbox.error(f"Internal error: {exc}")
            await outbox.close(1011)
        else:
            await outbox.close(1000)

    async def _serve(self, websocket: WebSocket, stream: StreamSession) -> str:
        """Process the client's messages in order; returns how the stream ended."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=_MAX_QUEUE)
        ending = {"done": False}

        async def read() -> None:
            try:
                while True:
                    try:
                        message = await asyncio.wait_for(
                            websocket.receive(), timeout=self.settings.idle_timeout
                        )
                    except TimeoutError:
                        await stream.outbox.error("Idle timeout")
                        return
                    if message["type"] == "websocket.disconnect":
                        return
                    text = message.get("text")
                    if text is None:
                        await stream.outbox.error("Binary messages are not supported; send JSON text")
                        continue
                    try:
                        msg = json.loads(text)
                    except json.JSONDecodeError:
                        await stream.outbox.error("Invalid JSON")
                        continue
                    if not isinstance(msg, dict):
                        await stream.outbox.error("Messages must be JSON objects")
                        continue
                    if msg.get("type") == "video.done":
                        ending["done"] = True
                    await queue.put(msg)
                    if ending["done"]:
                        return
            except (WebSocketDisconnect, RuntimeError):
                pass
            finally:
                if not ending["done"]:
                    gone.set()
                    with contextlib.suppress(asyncio.QueueFull):
                        queue.put_nowait(None)

        gone = asyncio.Event()
        reader = asyncio.create_task(read(), name=f"lore-reader-{stream.session_id}")
        try:
            while True:
                msg = await queue.get()
                if msg is None or gone.is_set():
                    # The client left (or idled out): drop queued frames nobody will query.
                    return "disconnected"
                kind = msg.get("type")
                if kind == "video.frame":
                    await stream.ingest(msg)
                elif kind == "video.query":
                    await stream.start_query(msg)
                elif kind == "video.done":
                    await stream.wait_query()
                    stats = await stream.stats()
                    closed = await stream.close()
                    await stream.outbox.send({"type": "session.done", "stats": {**stats, "closed": closed}})
                    return "done"
                elif kind == "ping":
                    await stream.outbox.send({"type": "pong"})
                elif kind == "session.config":
                    await stream.outbox.error("session.config was already received")
                else:
                    await stream.outbox.error(f"Unknown type: {kind}")
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
