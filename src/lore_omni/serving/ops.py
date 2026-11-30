"""LoRe attention for one tagged request, one decoder layer at a time.

Every operation sees the same per-layer inputs, in vLLM's flattened layout:
pre-RoPE ``query (T, H_q * d)``, pre-RoPE ``key`` and ``value (T, H_kv * d)``,
and *global* M-RoPE ``positions (3, T)`` (or ``(T,)`` for 1-D RoPE). Rotation
always goes through the layer's own vLLM ``rotary_emb``, so stored pre-RoPE
keys are re-embedded at their native coordinates.

* :class:`SinkWrite` — ``prefix``: causal self-attention, then ``set_sink``.
* :class:`PageWrite` — ``ingest``: attend ``[sink, window, unit]``, then
  ``append`` the unit as one page (``O(|W|)`` per unit, whatever the stream length).
* :class:`QueryFork` — ``query``: per-layer retrieval from layer ``l``'s own
  pre-RoPE queries, attention over ``[sink, retrieved_l, window, question]`` and
  a fork-local post-RoPE answer cache for decoding. Committed memory and the
  session clock are only ever read.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..pages import KVBlock, PageKV
from .protocol import LoReRequest

if TYPE_CHECKING:
    from .runtime import LoReSession

__all__ = [
    "AnswerKV",
    "HeadGeometry",
    "LayerAttention",
    "LayerInputs",
    "Operation",
    "PageWrite",
    "QueryFork",
    "SinkWrite",
    "causal_mask",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeadGeometry:
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scale: float


@dataclass(frozen=True)
class LayerInputs:
    """One request's rows at one layer."""

    query: Tensor
    """``(T, H_q * d)`` pre-RoPE queries."""
    key: Tensor
    """``(T, H_kv * d)`` pre-RoPE keys."""
    value: Tensor
    """``(T, H_kv * d)`` values."""
    positions: Tensor
    """``(3, T)`` M-RoPE or ``(T,)`` RoPE global positions."""

    @property
    def num_tokens(self) -> int:
        return int(self.query.shape[0])


class LayerAttention:
    """Rotary embedding and scaled-dot-product attention of one decoder layer.

    ``rotary`` is the vLLM module of that layer; ``forward_native`` is its
    out-of-place reference path, so the tensors handed in are never modified.
    """

    def __init__(self, index: int, rotary: nn.Module, heads: HeadGeometry) -> None:
        self.index = index
        self.rotary = rotary
        self.heads = heads

    def rotate(self, positions: Tensor, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        return self.rotary.forward_native(positions, query, key)

    def rotate_keys(self, positions: Tensor, keys: Tensor) -> Tensor:
        # vLLM rotary modules embed a (query, key) pair; keys alone are passed as both.
        return self.rotary.forward_native(positions, keys, keys)[1]

    def attend(self, query: Tensor, keys: Tensor, values: Tensor, mask: Tensor | None = None) -> Tensor:
        """``softmax(q k^T * scale + mask) v`` with GQA; post-RoPE ``(T, H_q d)`` x ``(S, H_kv d)``."""
        h = self.heads
        q = query.reshape(-1, h.num_heads, h.head_dim).transpose(0, 1)
        k = keys.reshape(-1, h.num_kv_heads, h.head_dim).transpose(0, 1)
        v = values.reshape(-1, h.num_kv_heads, h.head_dim).transpose(0, 1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=h.scale, enable_gqa=True)
        return out.transpose(0, 1).reshape(-1, h.num_heads * h.head_dim)

    def flat(self, block_tensor: Tensor) -> Tensor:
        """``(H_kv, T, d)`` memory layout to vLLM's ``(T, H_kv * d)``."""
        return block_tensor.transpose(0, 1).reshape(block_tensor.shape[1], -1)

    def heads_first(self, flat: Tensor) -> Tensor:
        """vLLM's ``(T, H_kv * d)`` to the memory layout ``(H_kv, T, d)``."""
        return flat.reshape(flat.shape[0], self.heads.num_kv_heads, self.heads.head_dim).transpose(0, 1)


def causal_mask(context: int, new: int, device: torch.device) -> Tensor:
    """``(new, context + new)`` boolean mask: every context column, then causal over the new rows."""
    columns = torch.arange(context + new, device=device)
    rows = torch.arange(new, device=device) + context
    return columns[None, :] <= rows[:, None]


class AnswerKV:
    """Fork-local post-RoPE KV of one query at one layer, with preallocated decode headroom."""

    def __init__(self, keys: Tensor, values: Tensor, headroom: int) -> None:
        length, width = keys.shape
        self._keys = keys.new_empty((length + headroom, width))
        self._values = values.new_empty((length + headroom, values.shape[1]))
        self._keys[:length].copy_(keys)
        self._values[:length].copy_(values)
        self.length = length

    def append(self, key: Tensor, value: Tensor) -> None:
        tokens = key.shape[0]
        if self.length + tokens > self._keys.shape[0]:
            raise RuntimeError("decode exceeded the answer cache reserved for max_tokens")
        self._keys[self.length : self.length + tokens].copy_(key)
        self._values[self.length : self.length + tokens].copy_(value)
        self.length += tokens

    @property
    def keys(self) -> Tensor:
        return self._keys[: self.length]

    @property
    def values(self) -> Tensor:
        return self._values[: self.length]

    @property
    def nbytes(self) -> int:
        return self._keys.nbytes + self._values.nbytes


class Operation(ABC):
    """The life of one tagged vLLM request on the worker.

    The runtime calls :meth:`begin` before each forward that schedules the
    request, :meth:`attend` once per layer, :meth:`end` after the forward and
    :meth:`release` when vLLM finishes or aborts the request.
    """

    def __init__(
        self,
        request: LoReRequest,
        session: LoReSession,
        layers: Sequence[LayerAttention],
        *,
        prompt_tokens: int,
        unit_tokens: int,
        max_tokens: int,
    ) -> None:
        self.request = request
        self.session = session
        self.layers = layers
        self.prompt_tokens = prompt_tokens
        self.unit_tokens = unit_tokens
        self.max_tokens = max_tokens
        self.offset = 0
        """Global position of local position 0 (the session clock at prefill)."""
        self.prefill = True
        self.forwards = 0

    def begin(self, num_tokens: int, prefill: bool) -> None:
        if prefill != (self.forwards == 0):
            raise RuntimeError(
                f"LoRe request {self.request.op_id}: unexpected {'prefill' if prefill else 'decode'}"
            )
        if prefill:
            if num_tokens != self.prompt_tokens:
                raise RuntimeError(
                    f"LoRe request {self.request.op_id} must prefill its {self.prompt_tokens} prompt tokens "
                    f"in one forward, got {num_tokens} (disable chunked prefill)"
                )
            self.offset = self.session.position_end
        self.prefill = prefill
        self.forwards += 1

    @abstractmethod
    def attend(self, layer: LayerAttention, x: LayerInputs) -> Tensor:
        """Attention output ``(T, H_q * d)`` for this request's rows."""

    def end(self) -> None:  # noqa: B027 - optional hook
        """Called once the forward finished every layer."""

    def release(self) -> None:  # noqa: B027 - optional hook
        """Free request-local state (vLLM finished or aborted the request)."""

    @property
    def nbytes(self) -> int:
        return 0


class _MemoryWrite(Operation):
    """Common path of ``prefix`` and ``ingest``: attend a committed context, stage, then commit."""

    def begin(self, num_tokens: int, prefill: bool) -> None:
        super().begin(num_tokens, prefill)
        if not prefill:
            raise RuntimeError(f"LoRe {self.request.op.value} requests are prefill-only (use max_tokens=1)")
        geometry = self.session.memory.geometry
        shape = (geometry.num_layers, geometry.num_kv_heads, num_tokens, geometry.head_dim)
        device = self.session.memory.device
        self._keys = torch.empty(shape, dtype=geometry.dtype, device=device)
        self._values = torch.empty(shape, dtype=geometry.dtype, device=device)
        self._positions: Tensor | None = None
        self._started = time.perf_counter()

    @abstractmethod
    def _context(self, layer: int) -> KVBlock | None:
        """Committed pre-RoPE context this write attends to."""

    @abstractmethod
    def _commit(self, keys: Tensor, values: Tensor, positions: Tensor) -> None: ...

    def attend(self, layer: LayerAttention, x: LayerInputs) -> Tensor:
        self._keys[layer.index].copy_(layer.heads_first(x.key))
        self._values[layer.index].copy_(layer.heads_first(x.value))
        self._positions = x.positions
        query, key = layer.rotate(x.positions, x.query, x.key)
        values = x.value
        context = self._context(layer.index)
        if context is not None and context.num_tokens:
            key = torch.cat([layer.rotate_keys(context.positions, layer.flat(context.keys)), key])
            values = torch.cat([layer.flat(context.values), values])
        mask = causal_mask(key.shape[0] - x.num_tokens, x.num_tokens, key.device)
        return layer.attend(query, key, values, mask)

    def end(self) -> None:
        assert self._positions is not None
        self._commit(self._keys, self._values, self._positions)
        self.session.position_end = int(self._positions.max()) + 1
        self.session.record_write(self.request.op, self.prompt_tokens, time.perf_counter() - self._started)
        del self._keys, self._values


class SinkWrite(_MemoryWrite):
    """``prefix``: the chat prefix becomes the exact, never-evicted attention sink."""

    def _context(self, layer: int) -> KVBlock | None:
        return None

    def _commit(self, keys: Tensor, values: Tensor, positions: Tensor) -> None:
        self.session.memory.set_sink(keys, values, positions)


class PageWrite(_MemoryWrite):
    """``ingest``: one temporal unit (timestamp and boundary tokens folded in) becomes one page."""

    def _context(self, layer: int) -> KVBlock | None:
        return self.session.memory.attention_context(layer)

    def _commit(self, keys: Tensor, values: Tensor, positions: Tensor) -> None:
        self.session.memory.append(PageKV(keys, values, positions))


class _Timer:
    """Accumulates GPU time of a few named phases with CUDA events (resolved once, at the end)."""

    def __init__(self, device: torch.device) -> None:
        self.enabled = device.type == "cuda"
        self.spans: dict[str, list[tuple[Any, Any]]] = {}

    def span(self, name: str) -> _Span:
        return _Span(self, name)

    def totals_ms(self) -> dict[str, float]:
        if not self.enabled:
            return {name: 0.0 for name in self.spans}
        torch.cuda.synchronize()
        return {name: sum(a.elapsed_time(b) for a, b in pairs) for name, pairs in self.spans.items()}


class _Span:
    def __init__(self, timer: _Timer, name: str) -> None:
        self.timer, self.name = timer, name

    def __enter__(self) -> None:
        if self.timer.enabled:
            self.start = torch.cuda.Event(enable_timing=True)
            self.start.record()

    def __exit__(self, *exc: object) -> None:
        if self.timer.enabled:
            stop = torch.cuda.Event(enable_timing=True)
            stop.record()
            self.timer.spans.setdefault(self.name, []).append((self.start, stop))


class QueryFork(Operation):
    """``query``: retrieval-augmented prefill and decoding on a fork of the session.

    Prompt rows ``[0, unit_tokens)`` hold an optional *provisional* unit (an odd
    frame awaiting its pair); it attends ``[sink, window]`` like an ingested unit
    and is never committed. The remaining rows are the question; their pre-RoPE
    queries drive retrieval and they attend ``[sink, retrieved_l, window,
    provisional unit, question]``.
    """

    def begin(self, num_tokens: int, prefill: bool) -> None:
        super().begin(num_tokens, prefill)
        if prefill:
            memory = self.session.memory
            self.retrieval = memory.retrieval()
            self.window_page_ids = memory.window_page_ids
            self.answer: list[AnswerKV | None] = [None] * len(self.layers)
            self.selected: list[list[int]] = []
            self.context_tokens: list[int] = []
            self.timer = _Timer(memory.device)
            self._started = time.perf_counter()
        elif num_tokens != 1:
            raise RuntimeError(
                f"LoRe query {self.request.op_id}: decode steps carry one token, got {num_tokens}"
            )

    def attend(self, layer: LayerAttention, x: LayerInputs) -> Tensor:
        return self._prefill(layer, x) if self.prefill else self._decode(layer, x)

    def _prefill(self, layer: LayerAttention, x: LayerInputs) -> Tensor:
        heads = layer.heads
        unit = self.unit_tokens
        question = x.query[unit:].reshape(-1, heads.num_heads, heads.head_dim).transpose(0, 1)
        with self.timer.span("retrieval"):
            selected = self.retrieval.retrieve(layer.index, question).page_ids
        with self.timer.span("reconstruction"):
            context = self.session.memory.attention_context(layer.index, selected)
        with self.timer.span("attention"):
            query, key = layer.rotate(x.positions, x.query, x.key)
            keys = torch.cat([layer.rotate_keys(context.positions, layer.flat(context.keys)), key])
            values = torch.cat([layer.flat(context.values), x.value])
            mask = causal_mask(context.num_tokens, x.num_tokens, keys.device)
            if unit and selected:
                # The provisional unit stands in for an ingested one: it sees no retrieved page.
                # Retrieved pages are archived, hence older than the window: they directly follow the sink.
                chosen = set(selected)
                retrieved = sum(
                    t for p, t in zip(context.page_ids, context.page_tokens, strict=True) if p in chosen
                )
                first = context.num_tokens - sum(context.page_tokens)
                mask[:unit, first : first + retrieved] = False
            output = layer.attend(query, keys, values, mask)
            self.answer[layer.index] = AnswerKV(keys, values, headroom=self.max_tokens)
        self.selected.append(list(selected))
        self.context_tokens.append(int(keys.shape[0]))
        return output

    def _decode(self, layer: LayerAttention, x: LayerInputs) -> Tensor:
        cache = self.answer[layer.index]
        assert cache is not None
        query, key = layer.rotate(x.positions, x.query, x.key)
        cache.append(key, x.value)
        return layer.attend(query, cache.keys, cache.values)

    def end(self) -> None:
        if self.prefill:
            self.session.record_receipt(self._receipt())
        else:
            receipt = self.session.receipts.get(self.request.op_id)
            if receipt is not None:
                receipt["decode_steps"] = self.forwards - 1

    def _receipt(self) -> dict[str, Any]:
        timings = self.timer.totals_ms()
        archived = set(self.retrieval.candidate_page_ids)
        return {
            "op_id": self.request.op_id,
            "session_id": self.session.session_id,
            "position_offset": self.offset,
            "prompt_tokens": self.prompt_tokens,
            "provisional_tokens": self.unit_tokens,
            "question_tokens": self.prompt_tokens - self.unit_tokens,
            "candidate_page_ids": sorted(archived),
            "window_page_ids": list(self.window_page_ids),
            "selected_page_ids": self.selected,
            "archived_hits": [len(archived.intersection(s)) for s in self.selected],
            "context_tokens": self.context_tokens,
            "retrieval_ms": timings.get("retrieval", 0.0),
            "reconstruction_ms": timings.get("reconstruction", 0.0),
            "attention_ms": timings.get("attention", 0.0),
            "prefill_ms": (time.perf_counter() - self._started) * 1e3,
            "decode_steps": 0,
        }

    def release(self) -> None:
        self.answer = [None] * len(self.layers)

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in getattr(self, "answer", ()) if a is not None)
