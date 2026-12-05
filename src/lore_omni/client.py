"""``LoReWebSocketClient``: stream video to ``lore-omni serve`` and ask questions about it.

::

    from lore_omni.client import LoReWebSocketClient

    async with await LoReWebSocketClient.connect(
        "ws://127.0.0.1:8000/v1/video/chat/stream", policy="lore", window_pages=12, resize_max_edge=448
    ) as client:
        for rgb, pts_s in frames:                          # uint8 RGB arrays, PIL images or JPEG/PNG bytes
            ack = await client.send_frame(rgb, pts_ms=pts_s * 1e3)
            print(ack["num_pages"], ack["segments"], ack["compression_ratio"])
        answer = client.query("What is the hand holding?", max_tokens=32)
        async for delta in answer:
            print(delta, end="", flush=True)
        print((await answer)["receipt"]["retrieval_ms"])
        stats = await client.close()                       # video.done -> session.done statistics

Only ``websockets`` (and Pillow, to encode arrays) are needed; neither torch nor vLLM.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import itertools
import json
from collections.abc import AsyncIterator, Generator
from typing import Any

__all__ = ["LoReStreamError", "LoReWebSocketClient", "QueryStream", "encode_frame"]

STREAM_PATH = "/v1/video/chat/stream"


class LoReStreamError(RuntimeError):
    """An ``error`` message from the server (``context`` holds its ``frame_id`` / ``op_id`` / ``query_id``)."""

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context = context or {}


def encode_frame(image: Any, *, quality: int = 90) -> bytes:
    """JPEG bytes of a ``uint8 (H, W, 3)`` RGB array or a PIL image; encoded bytes pass through."""
    if isinstance(image, bytes | bytearray | memoryview):
        return bytes(image)
    from PIL import Image

    if not isinstance(image, Image.Image):
        import numpy as np

        array = np.asarray(image)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"expected uint8 (H, W, 3) RGB, got {array.dtype} {array.shape}")
        image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def stream_url(url: str) -> str:
    """``ws://host:port`` / ``http://host:port`` -> the streaming endpoint URL."""
    if url.startswith("http://") or url.startswith("https://"):
        url = "ws" + url[len("http") :]
    if not url.rstrip("/").endswith(STREAM_PATH):
        url = url.rstrip("/") + STREAM_PATH
    return url


def _retrieve(future: asyncio.Future[Any]) -> None:
    """Mark a future's exception as retrieved: failures nobody awaited are not asyncio warnings."""
    if not future.cancelled():
        future.exception()


class QueryStream:
    """One question: async-iterate for text deltas, ``await`` for the ``response.text.done`` message."""

    def __init__(self, query_id: str) -> None:
        self.query_id = query_id
        self.op_id: str | None = None
        """Worker op id (names the retrieval receipt); set by ``response.start``."""
        self.text = ""
        self._deltas: asyncio.Queue[str | None] = asyncio.Queue()
        self._done: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._done.add_done_callback(_retrieve)

    def _start(self, message: dict[str, Any]) -> None:
        self.op_id = message.get("op_id")

    def _delta(self, delta: str) -> None:
        self.text += delta
        self._deltas.put_nowait(delta)

    def _finish(self, message: dict[str, Any] | None = None, error: BaseException | None = None) -> None:
        if self._done.done():
            return
        if error is not None:
            self._done.set_exception(error)
        else:
            self._done.set_result(message or {})
        self._deltas.put_nowait(None)

    @property
    def done(self) -> bool:
        return self._done.done()

    async def __aiter__(self) -> AsyncIterator[str]:
        while (delta := await self._deltas.get()) is not None:
            yield delta
        await self._done  # raises the server error, if any

    async def result(self) -> dict[str, Any]:
        """The ``response.text.done`` message: ``text``, ``status``, ``receipt``, ``latency_s``, ..."""
        return await asyncio.shield(self._done)

    def __await__(self) -> Generator[Any, None, dict[str, Any]]:
        return self.result().__await__()


class LoReWebSocketClient:
    """A connected, configured LoRe streaming session (create it with :meth:`connect`)."""

    def __init__(self, websocket: Any, ready: dict[str, Any], *, jpeg_quality: int = 90) -> None:
        self.websocket = websocket
        self.ready = ready
        self.session_id: str = ready["session_id"]
        self.spec: dict[str, Any] = ready.get("spec", {})
        self.jpeg_quality = jpeg_quality
        self.errors: list[LoReStreamError] = []
        """Server errors not tied to a frame or a query."""
        self.last_ack: dict[str, Any] | None = None
        self._frame_ids = itertools.count()
        self._query_ids = itertools.count()
        self._acks: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._queries: dict[str, QueryStream] = {}
        self._pongs: list[asyncio.Future[None]] = []
        self._session_done: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._session_done.add_done_callback(_retrieve)
        self._reader = asyncio.create_task(self._read())

    @classmethod
    async def connect(
        cls, url: str, *, open_timeout: float = 60.0, jpeg_quality: int = 90, **config: Any
    ) -> LoReWebSocketClient:
        """Connect and send ``session.config`` (``policy``, ``window_pages``, ``resize_max_edge``, ...).

        ``url`` may be the server root (``ws://host:port`` or ``http://host:port``) or the endpoint URL.
        """
        from websockets.asyncio.client import connect

        websocket = await connect(stream_url(url), open_timeout=open_timeout, max_size=None)
        try:
            await websocket.send(json.dumps({"type": "session.config", **config}))
            ready = json.loads(await asyncio.wait_for(websocket.recv(), timeout=open_timeout))
            if ready.get("type") != "session.ready":
                raise LoReStreamError(ready.get("message", f"unexpected {ready.get('type')!r}"), ready)
        except BaseException:
            await websocket.close()
            raise
        return cls(websocket, ready, jpeg_quality=jpeg_quality)

    async def __aenter__(self) -> LoReWebSocketClient:
        return self

    async def __aexit__(self, exc_type: Any, *_: Any) -> None:
        if exc_type is None and not self._session_done.done():
            await self.close()
        else:
            await self.abort()

    # ------------------------------------------------------------------ requests
    async def send_frame(
        self, image: Any, *, pts_ms: float | None = None, frame_id: str | None = None, wait: bool = True
    ) -> Any:
        """Send one frame; returns its ``video.frame.ack`` (or, with ``wait=False``, a future of it).

        ``pts_ms`` is the presentation time (strictly increasing; default: the server's arrival clock).
        A rejected frame raises :class:`LoReStreamError` (the session goes on).
        """
        frame_id = frame_id or f"f{next(self._frame_ids)}"
        data = base64.b64encode(encode_frame(image, quality=self.jpeg_quality)).decode("ascii")
        message: dict[str, Any] = {"type": "video.frame", "data": data, "frame_id": frame_id}
        if pts_ms is not None:
            message["pts_ms"] = pts_ms
        ack = self._acks[frame_id] = asyncio.get_running_loop().create_future()
        ack.add_done_callback(_retrieve)
        await self._send(message)
        return await ack if wait else ack

    def query(self, text: str, **params: Any) -> QueryStream:
        """Ask about everything streamed so far (``max_tokens``, ``temperature``, ``top_p``, ``seed``, ...).

        The question is sent immediately; a new query interrupts the active one
        (its stream then finishes with ``status == "interrupted"``).
        """
        stream = QueryStream(f"q{next(self._query_ids)}")
        self._queries[stream.query_id] = stream
        message = {"type": "video.query", "query_id": stream.query_id, "text": text, **params}
        task = asyncio.get_running_loop().create_task(self._send(message))

        def sent(task: asyncio.Task[None]) -> None:
            if not task.cancelled() and task.exception() is not None:
                self._queries.pop(stream.query_id, None)
                stream._finish(error=LoReStreamError(f"cannot send the query: {task.exception()}"))

        task.add_done_callback(sent)
        return stream

    async def ask(self, text: str, **params: Any) -> dict[str, Any]:
        """:meth:`query` and wait for the final message."""
        return await self.query(text, **params)

    async def ping(self, timeout: float = 30.0) -> None:
        pong = asyncio.get_running_loop().create_future()
        self._pongs.append(pong)
        await self._send({"type": "ping"})
        await asyncio.wait_for(pong, timeout)

    async def close(self, timeout: float = 120.0) -> dict[str, Any]:
        """Send ``video.done``; returns the ``session.done`` statistics (the server waits for the active query)."""
        if not self._session_done.done():
            with contextlib.suppress(Exception):
                await self._send({"type": "video.done"})
        try:
            return await asyncio.wait_for(asyncio.shield(self._session_done), timeout)
        finally:
            await self.abort()

    async def abort(self) -> None:
        """Drop the connection without ``video.done`` (the server still releases the session)."""
        with contextlib.suppress(Exception):
            await self.websocket.close()
        with contextlib.suppress(BaseException):
            await self._reader

    # ------------------------------------------------------------------ transport
    async def _send(self, message: dict[str, Any]) -> None:
        await self.websocket.send(json.dumps(message))

    async def _read(self) -> None:
        reason: LoReStreamError | None = None
        try:
            async for raw in self.websocket:
                self._dispatch(json.loads(raw))
        except Exception as exc:  # connection lost
            reason = LoReStreamError(f"connection lost: {exc}")
        finally:
            if reason is None:
                last = self.errors[-1].message if self.errors else "the server closed the session"
                reason = LoReStreamError(last)
            self._fail_all(reason)

    def _dispatch(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        query = self._queries.get(message.get("query_id") or "")
        if kind == "video.frame.ack":
            self.last_ack = message
            future = self._acks.pop(message.get("frame_id") or "", None)
            if future is not None and not future.done():
                future.set_result(message)
        elif kind == "response.start" and query is not None:
            query._start(message)
        elif kind == "response.text.delta" and query is not None:
            query._delta(message.get("delta", ""))
        elif kind == "response.text.done" and query is not None:
            self._queries.pop(query.query_id, None)
            query._finish(message)
        elif kind == "session.done":
            if not self._session_done.done():
                self._session_done.set_result(message.get("stats", {}))
        elif kind == "pong":
            while self._pongs:
                pong = self._pongs.pop(0)
                if not pong.done():
                    pong.set_result(None)
                    break
        elif kind == "error":
            error = LoReStreamError(message.get("message", "error"), message)
            future = self._acks.pop(message.get("frame_id") or "", None)
            if future is not None:
                if not future.done():
                    future.set_exception(error)
            elif query is not None:
                self._queries.pop(query.query_id, None)
                query._finish(error=error)
            else:
                self.errors.append(error)

    def _fail_all(self, error: LoReStreamError) -> None:
        for future in [*self._acks.values(), *self._pongs]:
            if not future.done():
                future.set_exception(error)
        for query in self._queries.values():
            query._finish(error=error)
        self._acks.clear()
        self._pongs.clear()
        self._queries.clear()
        if not self._session_done.done():
            self._session_done.set_exception(error)
