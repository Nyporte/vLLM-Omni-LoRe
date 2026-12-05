"""Worker-side LoRe runtime: sessions, tagged requests and the per-forward step.

One :class:`LoReRuntime` lives in the Stage-0 model runner. It owns

* the sessions (:class:`LoReSession`: a :class:`~lore_omni.StreamingKVMemory`,
  the monotonic global M-RoPE clock ``position_end`` and retrieval receipts);
* the tagged requests currently known to vLLM (one :class:`~.ops.Operation` each);
* the *step* of the forward in flight — which rows of vLLM's flattened batch
  belong to which operation — consulted by the attention seam at every layer.

Requests without a LoRe tag never enter the step: when a forward schedules none,
:meth:`LoReRuntime.forward` is a no-op and the seam is a pure pass-through.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from ..archive import LoReArchive
from ..config import KVGeometry
from ..memory import StreamingKVMemory
from .ops import LayerAttention, LayerInputs, Operation, PageWrite, QueryFork, SinkWrite
from .protocol import LoReOp, LoReRequest, SessionSpec

__all__ = ["LoReRuntime", "LoReSession"]

logger = logging.getLogger(__name__)

_OPERATIONS: dict[LoReOp, type[Operation]] = {
    LoReOp.PREFIX: SinkWrite,
    LoReOp.INGEST: PageWrite,
    LoReOp.QUERY: QueryFork,
}


class LoReSession:
    """One video stream: its memory, its global position clock and its receipts."""

    max_receipts = 256

    def __init__(self, session_id: str, spec: SessionSpec, memory: StreamingKVMemory) -> None:
        self.session_id = session_id
        self.spec = spec
        self.memory = memory
        self.position_end = 0
        """Next free global M-RoPE position; advanced only by committed writes."""
        self.receipts: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self.writes: dict[str, dict[str, float]] = {}

    def record_write(self, op: LoReOp, tokens: int, seconds: float) -> None:
        entry = self.writes.setdefault(op.value, {"count": 0, "tokens": 0, "total_ms": 0.0, "max_ms": 0.0})
        entry["count"] += 1
        entry["tokens"] += tokens
        entry["total_ms"] += seconds * 1e3
        entry["max_ms"] = max(entry["max_ms"], seconds * 1e3)

    def record_receipt(self, receipt: dict[str, Any]) -> None:
        self.receipts[receipt["op_id"]] = receipt
        while len(self.receipts) > self.max_receipts:
            self.receipts.popitem(last=False)

    def summary(self) -> dict[str, Any]:
        """Constant-size telemetry for per-frame acknowledgements (no page or segment lists)."""
        memory = self.memory
        ledger = memory.ledger()
        archive = memory.archive
        return {
            "session_id": self.session_id,
            "position_end": self.position_end,
            "num_pages": memory.num_pages,
            "window_pages": ledger.window_pages,
            "archived_pages": ledger.archived_pages,
            "segments": len(archive.segments()) if isinstance(archive, LoReArchive) else 0,
            "compression_ratio": ledger.compression_ratio,
            "archive_bytes": ledger.archive_bytes,
            "gpu_bytes": ledger.gpu_bytes,
            "cpu_bytes": ledger.cpu_bytes,
        }

    def stats(self) -> dict[str, Any]:
        memory = self.memory
        trace = memory.segmentation_trace
        reasons = collections.Counter(event.reason.value for event in trace)
        segments = memory.archive.segments() if isinstance(memory.archive, LoReArchive) else []
        return {
            "session_id": self.session_id,
            "spec": self.spec.to_dict(),
            "position_end": self.position_end,
            "num_pages": memory.num_pages,
            "window_page_ids": list(memory.window_page_ids),
            "archived_page_ids": list(memory.archived_page_ids),
            "memory": memory.stats(),
            "ledger": memory.ledger().as_dict(),
            "segmentation": {
                "events": len(trace),
                "cuts": sum(event.cut for event in trace),
                "reasons": dict(reasons),
            },
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "page_ids": list(s.page_ids),
                    "state": s.state.value,
                    "layout": None if s.layout is None else s.layout.value,
                }
                for s in segments
            ],
            "writes": {op: dict(entry) for op, entry in self.writes.items()},
        }


@dataclass
class _Rows:
    """The contiguous rows of one tagged request in the flattened batch."""

    op: Operation
    rows: slice
    captured: tuple[Tensor, Tensor, Tensor] | None = None


@dataclass
class _Step:
    rows: list[_Rows] = field(default_factory=list)


class LoReRuntime:
    """All LoRe state of one Stage-0 worker."""

    def __init__(
        self,
        layers: Sequence[LayerAttention],
        *,
        position_dims: int,
        dtype: torch.dtype,
        device: torch.device,
        disabled_reason: str | None = None,
    ) -> None:
        self.layers = list(layers)
        self.position_dims = position_dims
        self.dtype = dtype
        self.device = device
        self.disabled_reason = disabled_reason
        self.sessions: dict[str, LoReSession] = {}
        self._ops: dict[str, Operation] = {}
        self._step: _Step | None = None
        self.forwards = 0
        self.mixed_forwards = 0

    @classmethod
    def disabled(cls, reason: str) -> LoReRuntime:
        return cls(
            (), position_dims=1, dtype=torch.float32, device=torch.device("cpu"), disabled_reason=reason
        )

    @property
    def enabled(self) -> bool:
        return self.disabled_reason is None

    def _require_enabled(self) -> None:
        if not self.enabled:
            raise RuntimeError(f"LoRe sessions are unavailable on this engine: {self.disabled_reason}")

    def _session(self, session_id: str) -> LoReSession:
        try:
            return self.sessions[session_id]
        except KeyError:
            raise KeyError(f"unknown LoRe session {session_id!r}") from None

    # ------------------------------------------------------------------ control plane
    def create_session(self, session_id: str, spec: SessionSpec) -> dict[str, Any]:
        self._require_enabled()
        if session_id in self.sessions:
            raise ValueError(f"LoRe session {session_id!r} already exists")
        heads = self.layers[0].heads
        geometry = KVGeometry(
            num_layers=len(self.layers),
            num_kv_heads=heads.num_kv_heads,
            head_dim=heads.head_dim,
            max_page_tokens=spec.max_page_tokens,
            position_dims=self.position_dims,
            dtype=self.dtype,
        )
        memory = StreamingKVMemory(geometry, spec.memory_config(self.device))
        self.sessions[session_id] = LoReSession(session_id, spec, memory)
        logger.info("LoRe session %s created: %s", session_id, spec.to_dict())
        return self.sessions[session_id].stats()

    def close_session(self, session_id: str) -> dict[str, Any]:
        session = self._session(session_id)
        released = [req_id for req_id, op in self._ops.items() if op.session is session]
        self.release(released)
        del self.sessions[session_id]
        logger.info("LoRe session %s closed (%d request states released)", session_id, len(released))
        return {"session_id": session_id, "released_requests": len(released)}

    def session_stats(self, session_id: str) -> dict[str, Any]:
        return self._session(session_id).stats()

    def session_summary(self, session_id: str) -> dict[str, Any]:
        return self._session(session_id).summary()

    def receipt(self, session_id: str, op_id: str) -> dict[str, Any] | None:
        return self._session(session_id).receipts.get(op_id)

    def stats(self) -> dict[str, Any]:
        queries = [op for op in self._ops.values() if isinstance(op, QueryFork)]
        return {
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason,
            "sessions": sorted(self.sessions),
            "active_requests": len(self._ops),
            "active_queries": len(queries),
            "answer_kv_bytes": sum(op.nbytes for op in queries),
            "forwards": self.forwards,
            "mixed_forwards": self.mixed_forwards,
            "num_layers": len(self.layers),
        }

    # ------------------------------------------------------------------ data plane
    def admit(
        self, req_id: str, request: LoReRequest, *, prompt_tokens: int, unit_tokens: int, max_tokens: int
    ) -> None:
        """Register a tagged request scheduled for the first time (or resumed after preemption)."""
        self._require_enabled()
        session = self._session(request.session_id)
        spec = session.spec
        if request.op is LoReOp.PREFIX and (unit_tokens or session.memory.num_pages or session.position_end):
            raise ValueError(f"{request.op_id}: prefix must be text-only and the first write of its session")
        if request.op is LoReOp.INGEST:
            if not unit_tokens:
                raise ValueError(f"{request.op_id}: an ingest request must carry one video unit")
            if prompt_tokens > spec.max_page_tokens:
                raise ValueError(
                    f"{request.op_id}: unit of {prompt_tokens} tokens exceeds max_page_tokens={spec.max_page_tokens}"
                )
        self.release([req_id])
        self._ops[req_id] = _OPERATIONS[request.op](
            request,
            session,
            self.layers,
            prompt_tokens=prompt_tokens,
            unit_tokens=unit_tokens,
            max_tokens=max_tokens,
        )

    def release(self, req_ids: Iterable[str]) -> None:
        """Forget finished, aborted or preempted requests and free their fork-local state."""
        for req_id in req_ids:
            op = self._ops.pop(req_id, None)
            if op is not None:
                op.release()

    @contextlib.contextmanager
    def forward(self, input_batch: Any) -> Iterator[None]:
        """Scope of one model forward; publishes this batch's LoRe rows to the attention seam."""
        num_reqs = input_batch.num_reqs
        bounds = input_batch.query_start_loc_np
        step = _Step()
        for index, req_id in enumerate(input_batch.req_ids[:num_reqs]):
            op = self._ops.get(req_id)
            if op is not None:
                start, stop = int(bounds[index]), int(bounds[index + 1])
                op.begin(stop - start, bool(input_batch.is_prefilling_np[index]))
                step.rows.append(_Rows(op, slice(start, stop)))
        if not step.rows:
            yield
            return
        writers = [r.op.session.session_id for r in step.rows if r.op.request.op.mutates_memory]
        if len(writers) != len(set(writers)):
            raise RuntimeError("two LoRe writes of one session were batched together; serialize them")
        self.forwards += 1
        self.mixed_forwards += len(step.rows) < num_reqs
        started = time.perf_counter()
        self._step = step
        try:
            yield
        finally:
            self._step = None
        for rows in step.rows:
            rows.op.end()
        logger.debug(
            "LoRe forward: %d tagged requests in %.1f ms",
            len(step.rows),
            (time.perf_counter() - started) * 1e3,
        )

    # ------------------------------------------------------------------ attention seam
    @property
    def capturing(self) -> bool:
        return self._step is not None

    def capture(self, layer: int, positions: Tensor, query: Tensor, key: Tensor) -> None:
        """Record pre-RoPE ``q``/``k`` and global positions of every tagged row (before vLLM rotates in place)."""
        assert self._step is not None
        for rows in self._step.rows:
            span = rows.rows
            rows.captured = (query[span].clone(), key[span].clone(), positions[..., span] + rows.op.offset)

    def attend(self, layer: int, value: Tensor, output: Tensor) -> None:
        """Overwrite the attention output of every tagged row with LoRe attention."""
        assert self._step is not None
        attention = self.layers[layer]
        for rows in self._step.rows:
            assert rows.captured is not None, "the rotary seam did not run before attention"
            query, key, positions = rows.captured
            rows.captured = None
            inputs = LayerInputs(query, key, value[rows.rows], positions)
            output[rows.rows] = rows.op.attend(attention, inputs)
