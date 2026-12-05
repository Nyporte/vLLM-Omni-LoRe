"""Asynchronous client API: :class:`LoReOmniEngine` and :class:`LoReVideoSession`.

``LoReOmniEngine`` is a thin owner of a stock :class:`vllm_omni.AsyncOmni`
started with the LoRe worker. It serves ordinary requests unchanged
(:meth:`LoReOmniEngine.generate`) and opens streaming video sessions::

    engine = await LoReOmniEngine.create("Qwen/Qwen3-VL-4B-Instruct")
    session = await engine.open_session(SessionSpec(policy="lore", window_pages=12))
    for rgb, pts in decoded_frames:
        await session.push_frame(rgb, pts)            # commits every second frame
    answer = session.ask("What is the hand holding?")
    async for delta in answer:                       # streaming text
        print(delta, end="")
    result = await answer                            # text + retrieval receipt
    print(await session.stats())
    await session.close()

Each operation is one vLLM request tagged through ``SamplingParams.extra_args``;
session lifecycle and telemetry go through ``collective_rpc``.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
import uuid
from collections.abc import AsyncIterator, Generator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from vllm import SamplingParams

from .protocol import LoReOp, LoReRequest, SessionSpec
from .video import FramePairer, ModelFamily, QwenVLPrompts, VideoFrame

__all__ = [
    "LORE_WORKER_CLS",
    "Answer",
    "AnswerStream",
    "LoReOmniEngine",
    "LoReVideoSession",
    "lore_engine_args",
    "request_output",
]

logger = logging.getLogger(__name__)

LORE_WORKER_CLS = "lore_omni.serving.worker.LoReARWorker"
"""Engine argument ``worker_cls`` selecting :class:`~lore_omni.serving.worker.LoReARWorker`."""


def lore_engine_args(**overrides: Any) -> dict[str, Any]:
    """Engine arguments of a LoRe-capable Stage-0 engine.

    * ``worker_cls`` selects :class:`~lore_omni.serving.worker.LoReARWorker`;
    * ``enforce_eager`` — LoRe attention is dynamic Python, outside CUDA graphs and ``torch.compile``;
    * no chunked prefill — every LoRe prompt is prefilled in one forward;
    * no prefix caching — a LoRe prompt's meaning depends on its session, not only on its tokens.
    """
    args: dict[str, Any] = {
        "worker_cls": LORE_WORKER_CLS,
        "enforce_eager": True,
        "enable_chunked_prefill": False,
        "enable_prefix_caching": False,
        "max_model_len": 8192,
    }
    args.update(overrides)
    args.setdefault("max_num_batched_tokens", args["max_model_len"])
    return args


def request_output(output: Any) -> Any:
    """The vLLM ``RequestOutput`` of one ``AsyncOmni.generate`` item (unwraps ``OmniRequestOutput``)."""
    return getattr(output, "request_output", None) or output


def _first_completion(output: Any) -> Any:
    return request_output(output).outputs[0]


@dataclass
class Answer:
    text: str
    token_ids: list[int]
    receipt: dict[str, Any] | None
    """Worker-side retrieval receipt: per-layer page ids and the latency breakdown."""
    latency_s: float
    first_token_s: float | None
    provisional_pts: float | None = None
    """PTS of the unpaired frame shown provisionally, if any."""
    extras: dict[str, Any] = field(default_factory=dict)


class AnswerStream:
    """The answer to one question: async-iterate for text deltas, ``await`` for the :class:`Answer`.

    The request is submitted when the stream is created, so the question is
    pinned to the stream state at :meth:`LoReVideoSession.ask` time.
    :meth:`aclose` aborts it.
    """

    def __init__(
        self, session: LoReVideoSession, op_id: str, outputs: AsyncIterator[Any], provisional: float | None
    ):
        self._session = session
        self.op_id = op_id
        self._provisional = provisional
        self._text = ""
        self._token_ids: list[int] = []
        self._started = time.perf_counter()
        self._first: float | None = None
        self._latency = 0.0
        self._result: Answer | None = None
        self._deltas: asyncio.Queue[str | None] = asyncio.Queue()
        self._task = asyncio.get_running_loop().create_task(self._pump(outputs))
        session._answers.add(self)
        self._task.add_done_callback(lambda _: session._answers.discard(self))

    async def _pump(self, outputs: AsyncIterator[Any]) -> None:
        try:
            async for output in outputs:
                completion = _first_completion(output)
                delta = completion.text[len(self._text) :]
                if self._first is None and completion.token_ids:
                    self._first = time.perf_counter() - self._started
                self._text, self._token_ids = completion.text, list(completion.token_ids)
                if delta:
                    self._deltas.put_nowait(delta)
        finally:
            self._latency = time.perf_counter() - self._started
            self._deltas.put_nowait(None)

    async def __aiter__(self) -> AsyncIterator[str]:
        while (delta := await self._deltas.get()) is not None:
            yield delta
        await self._task

    async def result(self) -> Answer:
        if self._result is None:
            await self._task
            receipt = await self._session.receipt(self.op_id)
            self._result = Answer(
                self._text, self._token_ids, receipt, self._latency, self._first, self._provisional
            )
        return self._result

    def __await__(self) -> Generator[Any, None, Answer]:
        return self.result().__await__()

    @property
    def done(self) -> bool:
        """Whether generation has ended (finished, failed or aborted)."""
        return self._task.done()

    @property
    def text(self) -> str:
        """Text generated so far."""
        return self._text

    async def aclose(self) -> None:
        """Abort the question (vLLM aborts the request; the worker frees its answer cache)."""
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task


class LoReOmniEngine:
    """An :class:`AsyncOmni` engine whose Stage-0 worker hosts LoRe sessions."""

    def __init__(
        self, omni: Any, prompts: QwenVLPrompts, *, model: str = "", vision_alignment: int | None = None
    ) -> None:
        self.omni = omni
        self.prompts = prompts
        self.model = model
        self.vision_alignment = vision_alignment or prompts.family.vision_alignment
        """Frame edge granularity, in pixels, of one merged vision token (``patch_size * merge_size``)."""
        self._request_ids = itertools.count()

    @classmethod
    async def create(cls, model: str, **engine_args: Any) -> LoReOmniEngine:
        """Start ``AsyncOmni(model, **lore_engine_args(**engine_args))``."""
        from transformers import AutoConfig
        from vllm_omni.entrypoints.async_omni import AsyncOmni

        from .pipelines import register_pipelines

        # vLLM loads general plugins in engine processes only; the client resolves the topology first.
        register_pipelines()
        hf_config = AutoConfig.from_pretrained(model)
        family = ModelFamily(hf_config.model_type)
        vision = hf_config.vision_config
        alignment = vision.patch_size * vision.spatial_merge_size
        omni = AsyncOmni(model=model, **lore_engine_args(**engine_args))
        try:
            tokenizer = await omni.get_tokenizer()
            engine = cls(omni, QwenVLPrompts(tokenizer, family), model=model, vision_alignment=alignment)
            status = await engine.runtime_stats()
        except BaseException:
            omni.shutdown()
            raise
        if not status["enabled"]:
            omni.shutdown()
            raise RuntimeError(f"LoRe is disabled on this engine: {status['disabled_reason']}")
        return engine

    # ------------------------------------------------------------------ control plane
    async def rpc(self, method: str, *args: Any, timeout: float | None = 60.0) -> Any:
        """Call ``LoReARWorker.<method>`` on the Stage-0 worker and return its result."""
        results = await self.omni.collective_rpc(method, timeout=timeout, args=args, stage_ids=[0])
        result = results[0]
        while isinstance(result, list) and len(result) == 1:  # stage replica -> worker rank
            result = result[0]
        if isinstance(result, dict) and (result.get("todo") or result.get("error")):
            raise RuntimeError(f"{method} failed on the Stage-0 worker: {result}")
        return result

    async def runtime_stats(self) -> dict[str, Any]:
        return await self.rpc("lore_runtime_stats")

    async def open_session(
        self, spec: SessionSpec | None = None, session_id: str | None = None
    ) -> LoReVideoSession:
        spec = spec or SessionSpec()
        session = LoReVideoSession(self, session_id or uuid.uuid4().hex[:12], spec)
        await session.open()
        return session

    # ------------------------------------------------------------------ data plane
    def generate(
        self, prompt: Any, sampling_params: SamplingParams, request_id: str | None = None
    ) -> AsyncIterator[Any]:
        """An ordinary (untagged) request, exactly as with a stock engine."""
        request_id = request_id or f"stock-{next(self._request_ids)}"
        return self.omni.generate(prompt, request_id=request_id, sampling_params_list=[sampling_params])

    def submit(
        self, prompt: Any, request: LoReRequest, sampling_params: SamplingParams
    ) -> AsyncIterator[Any]:
        """A tagged request; the tag is merged into ``sampling_params.extra_args``."""
        sampling_params.extra_args = {**(sampling_params.extra_args or {}), **request.extra_args()}
        request_id = f"lore-{request.session_id}-{request.op_id}"
        return self.omni.generate(prompt, request_id=request_id, sampling_params_list=[sampling_params])

    def shutdown(self) -> None:
        self.omni.shutdown()


class LoReVideoSession:
    """One live video stream: frames in, answers out, memory on the worker."""

    def __init__(self, engine: LoReOmniEngine, session_id: str, spec: SessionSpec) -> None:
        self.engine = engine
        self.session_id = session_id
        self.spec = spec
        self.frames = FramePairer()
        self._ops = itertools.count()
        self._writes = asyncio.Lock()
        self._answers: set[AnswerStream] = set()
        self.closed = False

    def _op(self, op: LoReOp) -> LoReRequest:
        return LoReRequest(self.session_id, op, f"{op.value}-{next(self._ops)}")

    async def _write(self, prompt: dict[str, Any], op: LoReOp) -> None:
        # Writes advance the session clock: one at a time, in stream order.
        params = SamplingParams(max_tokens=1, temperature=0.0, detokenize=False)
        async with self._writes:
            # Re-checked under the lock: a write must never reach the worker after ``close``.
            self._check_open()
            async for _ in self.engine.submit(prompt, self._op(op), params):
                pass

    async def open(self) -> None:
        await self.engine.rpc("lore_create_session", self.session_id, self.spec.to_dict())
        try:
            await self._write(self.engine.prompts.prefix_prompt(), LoReOp.PREFIX)
        except BaseException:
            await self.engine.rpc("lore_close_session", self.session_id)
            raise

    async def push_frame(self, rgb: np.ndarray, pts: float) -> bool:
        """Add a decoded frame; returns whether it completed (and committed) a unit."""
        self._check_open()
        unit = self.frames.push(rgb, pts)
        if unit is None:
            return False
        await self._write(self.engine.prompts.unit_prompt(unit), LoReOp.INGEST)
        return True

    def ask(self, question: str, *, max_tokens: int = 16, **sampling: Any) -> AnswerStream:
        """Answer ``question`` over everything seen so far (greedy unless ``sampling`` says otherwise).

        A pending unpaired frame is shown provisionally. The question runs on a
        fork: memory, its clock and later answers are unaffected by it.
        """
        self._check_open()
        pending: VideoFrame | None = self.frames.pending
        prompt = self.engine.prompts.question_prompt(question, pending)
        request = self._op(LoReOp.QUERY)
        params = SamplingParams(max_tokens=max_tokens, **{"temperature": 0.0, **sampling})
        outputs = self.engine.submit(prompt, request, params)
        return AnswerStream(self, request.op_id, outputs, None if pending is None else pending.pts)

    async def receipt(self, op_id: str) -> dict[str, Any] | None:
        return await self.engine.rpc("lore_receipt", self.session_id, op_id)

    async def stats(self) -> dict[str, Any]:
        """Memory, segmentation, write-latency and clock statistics of the session."""
        stats = await self.engine.rpc("lore_session_stats", self.session_id)
        stats["frames"] = {"received": self.frames.frames, "pending": self.frames.pending is not None}
        return stats

    async def summary(self) -> dict[str, Any]:
        """Constant-size memory telemetry: pages, segments, compression ratio, GPU / CPU bytes."""
        return await self.engine.rpc("lore_session_summary", self.session_id)

    async def ledger(self) -> dict[str, Any]:
        """Byte ledger of the session's memory, by category and device."""
        return (await self.engine.rpc("lore_session_stats", self.session_id))["ledger"]

    async def close(self) -> dict[str, Any]:
        """Abort in-flight questions, let an in-flight write finish, then drop the session on the worker.

        The order matters: a tagged request reaching the worker after its session
        is gone would be rejected inside vLLM's scheduler step. Idempotent.
        """
        if self.closed:
            return {"session_id": self.session_id, "released_requests": 0}
        self.closed = True  # no new writes or questions from here on
        for answer in list(self._answers):
            await answer.aclose()
        async with self._writes:
            return await self.engine.rpc("lore_close_session", self.session_id)

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError(f"LoRe session {self.session_id} is closed")
