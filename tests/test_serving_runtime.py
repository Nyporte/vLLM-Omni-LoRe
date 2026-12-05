"""Worker runtime and attention seam, without a model: exactness against full attention.

The seam wrappers are driven exactly as a vLLM decoder layer drives them —
``rotary_emb(positions, q, k)`` (rotating *in place*, like vLLM's Triton
M-RoPE kernel), then ``attn(q, k, v)`` — over vLLM's flattened batch layout,
with per-request *local* positions. Every LoRe output row is compared with
explicit attention over the global token stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from lore_omni import MemoryPolicy
from lore_omni.serving.attention import LoReAttention, LoReRotary
from lore_omni.serving.ops import HeadGeometry, LayerAttention
from lore_omni.serving.protocol import LoReOp, LoReRequest, SessionSpec
from lore_omni.serving.runtime import LoReRuntime

L, HQ, HKV, D = 2, 4, 2, 16
SCALE = D**-0.5
STOCK = 7.0


class Rope(nn.Module):
    """1-D neox RoPE with vLLM's ``forward_native`` (out-of-place) and an in-place ``forward``."""

    def _rotate(self, positions: Tensor, x: Tensor) -> Tensor:
        x = x.reshape(x.shape[0], -1, D).float()
        inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=x.device).float() / D))
        angles = positions.float()[:, None] * inv[None, :]
        cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]
        a, b = x[..., : D // 2], x[..., D // 2 :]
        return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1).flatten(1)

    def forward_native(self, positions: Tensor, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        return self._rotate(positions, query).to(query.dtype), self._rotate(positions, key).to(key.dtype)

    def forward(self, positions: Tensor, query: Tensor, key: Tensor) -> tuple[Tensor, Tensor]:
        rotated_q, rotated_k = self.forward_native(positions, query, key)
        query.copy_(rotated_q)
        key.copy_(rotated_k)
        return query, key


class StockAttention(nn.Module):
    """Stands in for vLLM's paged attention: a recognisable constant output."""

    def forward(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        return torch.full_like(query, STOCK)


@dataclass
class Stream:
    """Pre-RoPE per-layer ``q``/``k``/``v`` of a global token stream (positions = token index)."""

    q: Tensor
    k: Tensor
    v: Tensor

    @classmethod
    def random(cls, tokens: int, device: torch.device) -> Stream:
        return cls(
            torch.randn(L, tokens, HQ * D, device=device),
            torch.randn(L, tokens, HKV * D, device=device),
            torch.randn(L, tokens, HKV * D, device=device),
        )

    def reference(self, layer: int, rows: range, keys: list[int]) -> Tensor:
        """Attention of ``rows`` over ``keys`` (causal among keys inside ``rows``), global RoPE."""
        rope = Rope()
        index = torch.tensor(keys, device=self.q.device)
        q, _ = rope.forward_native(
            torch.tensor(list(rows), device=index.device),
            self.q[layer, rows.start : rows.stop],
            self.q[layer, rows.start : rows.stop],
        )
        k = rope.forward_native(index, self.k[layer, index], self.k[layer, index])[1]
        v = self.v[layer, index]
        q = q.reshape(len(rows), HQ, D).transpose(0, 1)
        k = k.reshape(len(keys), HKV, D).transpose(0, 1).repeat_interleave(HQ // HKV, 0)
        v = v.reshape(len(keys), HKV, D).transpose(0, 1).repeat_interleave(HQ // HKV, 0)
        allowed = torch.tensor(
            [[key < rows.start or key <= row for key in keys] for row in rows], device=q.device
        )
        scores = (q @ k.transpose(1, 2)) * SCALE
        scores = scores.masked_fill(~allowed, float("-inf"))
        return (scores.softmax(-1) @ v).transpose(0, 1).reshape(len(rows), HQ * D)


@dataclass
class Rows:
    req_id: str
    span: range
    """Global token indices of these rows."""
    local_start: int
    """vLLM's request-local position of the first row."""
    prefill: bool


class Driver:
    """Runs forwards through the seam wrappers the way a decoder layer does."""

    def __init__(self, runtime: LoReRuntime, stream: Stream) -> None:
        self.runtime, self.stream = runtime, stream
        self.rotary = [LoReRotary(Rope(), runtime, layer) for layer in range(L)]
        self.attn = [LoReAttention(StockAttention(), runtime, layer) for layer in range(L)]

    def step(self, *rows: Rows) -> list[Tensor]:
        sizes = [len(r.span) for r in rows]
        batch = SimpleNamespace(
            req_ids=[r.req_id for r in rows],
            num_reqs=len(rows),
            query_start_loc_np=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32),
            is_prefilling_np=np.array([r.prefill for r in rows]),
        )
        device = self.stream.q.device
        positions = torch.cat([torch.arange(len(r.span), device=device) + r.local_start for r in rows])
        index = torch.cat([torch.tensor(list(r.span), device=device) for r in rows])
        outputs = []
        with self.runtime.forward(batch):
            for layer in range(L):
                q, k = self.stream.q[layer, index].clone(), self.stream.k[layer, index].clone()
                q, k = self.rotary[layer](positions, q, k)
                outputs.append(self.attn[layer](q, k, self.stream.v[layer, index]))
        return outputs


def make_runtime(device: torch.device) -> LoReRuntime:
    layers = [LayerAttention(i, Rope(), HeadGeometry(HQ, HKV, D, SCALE)) for i in range(L)]
    return LoReRuntime(layers, position_dims=1, dtype=torch.float32, device=device)


def admit(
    runtime: LoReRuntime, req_id: str, op: LoReOp, tokens: int, *, unit: int = 0, max_tokens: int = 1
) -> None:
    runtime.admit(
        req_id, LoReRequest("s", op, req_id), prompt_tokens=tokens, unit_tokens=unit, max_tokens=max_tokens
    )


def assert_rows(
    outputs: list[Tensor], stream: Stream, rows: range, keys: list[int], select: slice = slice(None)
):
    for layer, out in enumerate(outputs):
        torch.testing.assert_close(out[select], stream.reference(layer, rows, keys), atol=2e-5, rtol=2e-5)


SINK, UNIT, QUESTION = 5, 7, 6


def write_stream(runtime: LoReRuntime, driver: Driver, units: int) -> list[list[Tensor]]:
    admit(runtime, "prefix", LoReOp.PREFIX, SINK)
    outs = [driver.step(Rows("prefix", range(SINK), 0, True))]
    runtime.release(["prefix"])
    for u in range(units):
        start = SINK + u * UNIT
        admit(runtime, f"unit{u}", LoReOp.INGEST, UNIT, unit=UNIT)
        outs.append(driver.step(Rows(f"unit{u}", range(start, start + UNIT), 0, True)))
        runtime.release([f"unit{u}"])
    return outs


def test_writes_and_query_equal_full_attention_without_eviction(device):
    units, decode = 4, 3
    end = SINK + units * UNIT
    stream = Stream.random(end + QUESTION + decode, device)
    runtime = make_runtime(device)
    runtime.create_session(
        "s", SessionSpec(policy=MemoryPolicy.WINDOW_ONLY, window_pages=16, max_page_tokens=UNIT)
    )
    driver = Driver(runtime, stream)

    outs = write_stream(runtime, driver, units)
    assert_rows(outs[0], stream, range(SINK), list(range(SINK)))
    for u, unit_out in enumerate(outs[1:]):
        start = SINK + u * UNIT
        assert_rows(unit_out, stream, range(start, start + UNIT), list(range(start + UNIT)))
    session = runtime.sessions["s"]
    assert session.position_end == end and session.memory.num_pages == units

    admit(runtime, "q", LoReOp.QUERY, QUESTION, max_tokens=decode + 1)
    out = driver.step(Rows("q", range(end, end + QUESTION), 0, True))
    assert_rows(out, stream, range(end, end + QUESTION), list(range(end + QUESTION)))
    for step in range(decode):
        token = end + QUESTION + step
        out = driver.step(Rows("q", range(token, token + 1), QUESTION + step, False))
        assert_rows(out, stream, range(token, token + 1), list(range(token + 1)))

    assert session.position_end == end and session.memory.num_pages == units, "a query committed state"
    receipt = runtime.receipt("s", "q")
    assert receipt["decode_steps"] == decode and receipt["position_offset"] == end
    assert receipt["context_tokens"] == [end + QUESTION] * L
    assert runtime.stats()["answer_kv_bytes"] > 0
    runtime.release(["q"])
    assert runtime.stats()["active_requests"] == 0 and runtime.stats()["answer_kv_bytes"] == 0


def test_exact_archive_retrieval_and_provisional_unit(device):
    units, window = 6, 2
    end = SINK + units * UNIT
    stream = Stream.random(end + UNIT + QUESTION, device)
    runtime = make_runtime(device)
    spec = SessionSpec(
        policy=MemoryPolicy.EXACT_ARCHIVE, window_pages=window, max_page_tokens=UNIT, top_k=units
    )
    runtime.create_session("s", spec)
    driver = Driver(runtime, stream)

    outs = write_stream(runtime, driver, units)
    sink = list(range(SINK))
    for u, unit_out in enumerate(outs[1:]):
        start = SINK + u * UNIT
        visible = [
            t for p in range(max(0, u - window), u) for t in range(SINK + p * UNIT, SINK + (p + 1) * UNIT)
        ]
        assert_rows(
            unit_out, stream, range(start, start + UNIT), sink + visible + list(range(start, start + UNIT))
        )
    session = runtime.sessions["s"]
    assert session.memory.archived_page_ids == tuple(range(units - window))

    # An odd frame shown provisionally: rows [0, UNIT) of the query are a unit that is never committed.
    admit(runtime, "q", LoReOp.QUERY, UNIT + QUESTION, unit=UNIT, max_tokens=1)
    out = driver.step(Rows("q", range(end, end + UNIT + QUESTION), 0, True))
    window_tokens = list(range(end - window * UNIT, end))
    provisional = range(end, end + UNIT)
    assert_rows(out, stream, provisional, sink + window_tokens + list(provisional), slice(0, UNIT))
    question = range(end + UNIT, end + UNIT + QUESTION)
    assert_rows(out, stream, question, list(range(end + UNIT + QUESTION)), slice(UNIT, None))

    receipt = runtime.receipt("s", "q")
    assert receipt["provisional_tokens"] == UNIT and receipt["question_tokens"] == QUESTION
    assert receipt["archived_hits"] == [units - window] * L
    assert session.position_end == end and session.memory.num_pages == units
    runtime.release(["q"])


def test_mixed_batch_leaves_stock_rows_untouched(device):
    stream = Stream.random(SINK + 2 * UNIT + 8, device)
    runtime = make_runtime(device)
    runtime.create_session(
        "s", SessionSpec(policy=MemoryPolicy.WINDOW_ONLY, window_pages=4, max_page_tokens=UNIT)
    )
    driver = Driver(runtime, stream)
    write_stream(runtime, driver, 1)

    start = SINK + UNIT
    admit(runtime, "u1", LoReOp.INGEST, UNIT, unit=UNIT)
    stock_rows = Rows("stock", range(start + UNIT, start + UNIT + 8), 3, True)
    outs = driver.step(stock_rows, Rows("u1", range(start, start + UNIT), 0, True))
    for layer, out in enumerate(outs):
        assert torch.all(out[:8] == STOCK), "a stock request's attention output was modified"
        torch.testing.assert_close(
            out[8:],
            stream.reference(layer, range(start, start + UNIT), list(range(start + UNIT))),
            atol=2e-5,
            rtol=2e-5,
        )
    assert runtime.stats()["mixed_forwards"] == 1

    # Forwards without tagged requests (stock traffic, dummy and profiling runs) never capture.
    forwards = runtime.forwards
    outs = driver.step(stock_rows)
    assert all(torch.all(out == STOCK) for out in outs) and runtime.forwards == forwards


def test_runtime_rejects_protocol_violations(device):
    runtime = make_runtime(device)
    runtime.create_session("s", SessionSpec(max_page_tokens=UNIT))
    with pytest.raises(ValueError, match="ingest request must carry one video unit"):
        admit(runtime, "a", LoReOp.INGEST, UNIT)
    with pytest.raises(ValueError, match="exceeds max_page_tokens"):
        admit(runtime, "a", LoReOp.INGEST, UNIT + 1, unit=UNIT + 1)
    with pytest.raises(ValueError, match="text-only"):
        admit(runtime, "a", LoReOp.PREFIX, SINK, unit=2)
    with pytest.raises(KeyError, match="unknown LoRe session"):
        runtime.admit(
            "a", LoReRequest("nope", LoReOp.QUERY, "a"), prompt_tokens=3, unit_tokens=0, max_tokens=1
        )
    with pytest.raises(ValueError, match="already exists"):
        runtime.create_session("s", SessionSpec())

    stream = Stream.random(2 * UNIT, device)
    driver = Driver(runtime, stream)
    admit(runtime, "a", LoReOp.INGEST, UNIT, unit=UNIT)
    admit(runtime, "b", LoReOp.INGEST, UNIT, unit=UNIT)
    with pytest.raises(RuntimeError, match="serialize"):
        driver.step(Rows("a", range(UNIT), 0, True), Rows("b", range(UNIT, 2 * UNIT), 0, True))
    admit(runtime, "c", LoReOp.QUERY, 4)
    with pytest.raises(RuntimeError, match="in one forward"):
        driver.step(Rows("c", range(2), 0, True))

    closed = runtime.close_session("s")
    assert closed["released_requests"] == 3 and runtime.stats()["active_requests"] == 0

    disabled = LoReRuntime.disabled("compiled")
    assert not disabled.enabled and not disabled.capturing
    with pytest.raises(RuntimeError, match="compiled"):
        disabled.create_session("s", SessionSpec())


@pytest.mark.parametrize("policy", [MemoryPolicy.LORE, MemoryPolicy.EXACT_ARCHIVE, MemoryPolicy.WINDOW_ONLY])
def test_session_summary_matches_the_full_stats(device, policy):
    """The constant-size per-frame summary agrees with the full session statistics and ledger."""
    runtime = make_runtime(device)
    runtime.create_session(
        "s", SessionSpec(policy=policy, window_pages=2, max_page_tokens=UNIT, key_rank=2, value_rank=2)
    )
    write_stream(runtime, Driver(runtime, Stream.random(SINK + 6 * UNIT, device)), 6)
    summary = runtime.session_summary("s")
    stats = runtime.session_stats("s")
    ledger = stats["ledger"]
    assert (
        summary["num_pages"] == stats["num_pages"] == 6 and summary["position_end"] == stats["position_end"]
    )
    for key in (
        "window_pages",
        "archived_pages",
        "compression_ratio",
        "archive_bytes",
        "gpu_bytes",
        "cpu_bytes",
    ):
        assert summary[key] == ledger[key], key
    assert summary["segments"] == len(stats["segments"])
    assert summary["window_pages"] == 2
    assert summary["archived_pages"] == (0 if policy is MemoryPolicy.WINDOW_ONLY else 4)
    assert (summary["segments"] > 0) == (policy is MemoryPolicy.LORE)
    with pytest.raises(KeyError, match="unknown LoRe session"):
        runtime.session_summary("nope")
