"""Session memory: deferred eviction encoding, policies, placement and the byte ledger."""

from __future__ import annotations

import dataclasses
import random

import pytest
import torch
from streams import ShotStream, mrope_positions

from lore_omni import (
    CodecConfig,
    KVGeometry,
    MemoryCategory,
    MemoryConfig,
    MemoryLedger,
    MemoryPolicy,
    PageKV,
    SegmentState,
    StreamingKVMemory,
)
from lore_omni.ledger import StorageRecord

GEOMETRY = KVGeometry(num_layers=4, num_kv_heads=2, head_dim=64, max_page_tokens=32, dtype=torch.float16)
CODEC = CodecConfig(key_rank=8, value_rank=16)


def _memory(
    policy: MemoryPolicy = MemoryPolicy.LORE, geometry: KVGeometry = GEOMETRY, **kwargs
) -> StreamingKVMemory:
    kwargs.setdefault("window_pages", 8)
    return StreamingKVMemory(geometry, MemoryConfig(policy=policy, codec=CODEC, **kwargs))


def _stream(geometry: KVGeometry = GEOMETRY, seed: int = 0) -> ShotStream:
    return ShotStream.low_rank(geometry, 8, 16, noise=0.05, seed=seed)


def _storage_ptrs(tensors) -> set[int]:
    return {t.untyped_storage().data_ptr() for t in tensors}


def _window_ptrs(memory: StreamingKVMemory) -> set[int]:
    return _storage_ptrs(r.tensor for r in memory.storage_records() if r.category is MemoryCategory.WINDOW)


@pytest.mark.parametrize("policy", [MemoryPolicy.LORE, MemoryPolicy.EXACT_ARCHIVE])
def test_window_resident_pages_add_zero_archive_bytes(device: torch.device, policy: MemoryPolicy) -> None:
    memory = _memory(policy)
    stream = _stream()
    window_bytes = memory.ledger()[MemoryCategory.WINDOW]
    assert window_bytes == 2 * 4 * 8 * 2 * 32 * 64 * 2 + 8 * 3 * 32 * 8  # K, V slot pools + position ids
    for _ in range(8):
        memory.append(stream.page())
        ledger = memory.ledger()
        assert ledger.archive_bytes == 0 and ledger.equivalent_raw_bytes == 0
        assert ledger[MemoryCategory.WINDOW] == window_bytes
    memory.append(stream.page())  # first eviction
    ledger = memory.ledger()
    assert memory.archived_page_ids == (0,)
    assert ledger.archive_bytes > 0
    assert ledger.equivalent_raw_bytes == GEOMETRY.raw_kv_bytes(32)


def test_deferred_encoding_over_220_units_keeps_gpu_memory_bounded(device: torch.device) -> None:
    """Every evicted page is encoded from its slot view; no retired GPU buffer is ever retained."""
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    memory = _memory(window_pages=8)
    window_ptrs = _window_ptrs(memory)
    assert len(window_ptrs) == 3  # K pool, V pool, position ids
    stream = _stream(seed=1)
    rng = random.Random(0)
    shot_left = rng.randint(3, 20)
    qr_peak = window_peak = 0
    for unit in range(220):
        if shot_left == 0:
            stream.new_shot()
            shot_left = rng.randint(3, 20)
        shot_left -= 1
        memory.append(stream.page(tokens=rng.choice([28, 32])))
        ledger = memory.ledger()
        # GPU holds exactly the window pool, the sink and FP64 QR state; the archive lives on the host.
        records = list(memory.storage_records())
        gpu_categories = {r.category for r in records if r.tensor.is_cuda}
        assert gpu_categories <= {MemoryCategory.WINDOW, MemoryCategory.QR_STATE}
        archived = [
            r.tensor for r in records if r.category not in (MemoryCategory.WINDOW, MemoryCategory.QR_STATE)
        ]
        assert all(not t.is_cuda for t in archived)
        assert not (_storage_ptrs(archived) & window_ptrs)
        assert _window_ptrs(memory) == window_ptrs  # the pool is never reallocated
        window_peak = max(window_peak, ledger[MemoryCategory.WINDOW])
        qr_peak = max(qr_peak, ledger[MemoryCategory.QR_STATE])
        torch.cuda.synchronize()
        live = torch.cuda.memory_allocated() - baseline
        # Live CUDA tensors == ledger GPU bytes (+ allocator rounding and the stream's shot axes).
        assert abs(live - ledger.gpu_bytes) < 1 << 20, (unit, live, ledger.gpu_bytes)
    assert window_peak == memory.ledger()[MemoryCategory.WINDOW]
    # At most one QR statistic per window page (open + sealed segments awaiting their basis fit).
    per_state = 2 * 4 * 2 * 64 * 64 * 8 + 3 * 2 * 4 * 2 * 8
    assert qr_peak <= 8 * per_state
    stats = memory.stats()
    assert stats["archived_pages"] == 212 and stats["window_pages"] == 8
    states = [s.state for s in memory.archive.segments()]  # type: ignore[attr-defined]
    assert states.count(SegmentState.OPEN) == 1
    # Every segment whose pages all left the window is archived, and its R_S is released.
    for segment in memory.archive._segments:  # type: ignore[attr-defined]  # noqa: SLF001
        if segment.state is SegmentState.ARCHIVED:
            assert segment.spectrum is None


def test_sealed_segments_park_qr_state_on_the_archive_device(device: torch.device) -> None:
    """Many short shots inside a large window: only the open segment's R_S stays on the GPU."""
    memory = _memory(window_pages=24)
    stream = _stream(seed=7)
    per_state = 2 * 4 * 2 * 32 * 64 * 8 + 3 * 2 * 4 * 2 * 8  # one-page R_S (k = 32 tokens) + scalars
    host_peak = 0
    for unit in range(40):
        if unit % 2 == 0:
            stream.new_shot()  # every other page cuts: up to 12 sealed segments wait inside the window
        memory.append(stream.page(tokens=32))
        qr = [r.tensor for r in memory.storage_records() if r.category is MemoryCategory.QR_STATE]
        gpu_qr = sum(t.untyped_storage().nbytes() for t in qr if t.is_cuda)
        host_qr = sum(t.untyped_storage().nbytes() for t in qr if not t.is_cuda)
        assert gpu_qr <= 2 * per_state  # the open segment only (at most two pages so far)
        host_peak = max(host_peak, host_qr)
    assert host_peak > 4 * per_state  # sealed statistics really were parked, not dropped
    segments = memory.archive.segments()  # type: ignore[attr-defined]
    assert sum(s.state is SegmentState.ARCHIVED for s in segments) >= 4
    assert memory.stats()["solver_cpu_fallbacks"] == 0  # parked R_S is fitted on the GPU, not by LAPACK


@pytest.mark.parametrize("policy", list(MemoryPolicy))
def test_policies_share_one_interface(device: torch.device, policy: MemoryPolicy) -> None:
    memory = _memory(policy, window_pages=6)
    stream = _stream(seed=2)
    pages = stream.shots([10, 14])
    sink_k = torch.randn(4, 2, 3, 64, device=device, dtype=torch.float16)
    memory.set_sink(sink_k, sink_k.clone(), torch.zeros(3, 3, dtype=torch.int64))
    for page in pages:
        memory.append(page)
    assert memory.window_page_ids == tuple(range(18, 24))
    session = memory.retrieval()
    result = session.retrieve(2, torch.randn(4, 5, 64, device=device))
    context = memory.attention_context(2, result.page_ids)
    if policy is MemoryPolicy.WINDOW_ONLY:
        assert memory.archived_page_ids == () and memory.stats()["dropped_pages"] == 18
        assert result.page_ids == ()
        with pytest.raises(KeyError):
            memory.read_pages(0, [0])
        assert memory.ledger().archive_bytes == 0 and memory.ledger().compression_ratio is None
    else:
        assert memory.archived_page_ids == tuple(range(18))
        assert len(result.page_ids) == 18  # default top_k covers everything
    assert context.page_ids == tuple(sorted(set(result.page_ids) | set(memory.window_page_ids)))
    assert context.num_tokens == 3 + 32 * len(context.page_ids)
    assert torch.equal(context.keys[:, :3], sink_k[2])
    window = memory.read_pages(2, memory.window_page_ids)
    assert torch.equal(window.keys, torch.cat([p.keys[2] for p in pages[18:]], dim=-2))


@pytest.mark.parametrize("position_dims", [1, 3])
def test_exact_archive_roundtrips_bitwise_with_positions(device: torch.device, position_dims: int) -> None:
    geometry = KVGeometry(
        num_layers=3,
        num_kv_heads=2,
        head_dim=64,
        max_page_tokens=40,
        position_dims=position_dims,
        dtype=torch.bfloat16,
    )
    memory = _memory(MemoryPolicy.EXACT_ARCHIVE, geometry, window_pages=3, arena_block_pages=4)
    stream = _stream(geometry, seed=3)
    pages = [stream.page(tokens=t) for t in (40, 33, 40, 17, 40, 29, 40, 40, 38, 40, 21)]
    for page in pages:
        memory.append(page)
    ids = memory.archived_page_ids
    assert ids == tuple(range(8))
    for layer in range(3):
        block = memory.read_pages(layer, [5, 1, 7, 0])
        chosen = [pages[i] for i in (0, 1, 5, 7)]
        assert block.page_ids == (0, 1, 5, 7) and block.page_tokens == tuple(p.num_tokens for p in chosen)
        assert torch.equal(block.keys, torch.cat([p.keys[layer] for p in chosen], dim=-2))
        assert torch.equal(block.values, torch.cat([p.values[layer] for p in chosen], dim=-2))
        assert torch.equal(block.positions, torch.cat([p.positions for p in chosen], dim=-1))
        assert block.positions.dim() == (1 if position_dims == 1 else 2)


def test_lore_reconstruction_preserves_positions_and_token_counts(device: torch.device) -> None:
    memory = _memory(window_pages=4)
    stream = _stream(seed=4)
    pages = [stream.page(tokens=t) for t in (32, 30, 32, 25, 32, 32, 31, 32, 32, 32)]
    for page in pages:
        memory.append(page)
    block = memory.read_pages(1, memory.archived_page_ids)
    assert block.page_tokens == (32, 30, 32, 25, 32, 32)
    assert torch.equal(block.positions, torch.cat([p.positions for p in pages[:6]], dim=-1))
    exact = torch.cat([p.keys[1] for p in pages[:6]], dim=-2).float()
    assert (
        float((block.keys.float() - exact).norm() / exact.norm()) < 0.2
    )  # noise outside the rank-8 subspace


def test_ledger_invariants_and_exact_accounting(device: torch.device) -> None:
    memory = _memory(window_pages=4, arena_block_pages=8)
    stream = _stream(seed=5)
    tokens = [32, 28] * 10
    for t in tokens:
        memory.append(stream.page(tokens=t))
    ledger = memory.ledger()
    assert ledger.total_bytes == ledger.gpu_bytes + ledger.cpu_bytes
    assert sum(ledger.bytes_by_category.values()) == ledger.total_bytes
    assert (
        ledger.gpu_bytes
        == ledger[MemoryCategory.WINDOW] + ledger[MemoryCategory.SINK] + ledger[MemoryCategory.QR_STATE]
    )
    archived = memory.archived_page_ids
    assert ledger.equivalent_raw_bytes == sum(GEOMETRY.raw_kv_bytes(t) for t in tokens[: len(archived)])
    assert ledger.compression_ratio == pytest.approx(ledger.equivalent_raw_bytes / ledger.archive_bytes)
    # Independent accounting of the factored archive from the schema.
    assert memory.stats()["dense_pages"] == 0
    n_pages, n_segments = len(archived), memory.archive.basis_fits  # type: ignore[attr-defined]
    L, H, P, d = 4, 2, 32, 64
    per_page = {
        MemoryCategory.COORDINATES: L * H * P * (8 + 16) * 2,
        MemoryCategory.RESIDUALS: L * H * 2 * (2 + d * 2),
        MemoryCategory.RETRIEVAL_METADATA: L * H * (d + 8 + P + P) * 4,
        MemoryCategory.PAGE_METADATA: 8 * 3 + 3 * P * 8,
    }
    for category, size in per_page.items():
        expected = n_pages * size + (n_segments * 8 if category is MemoryCategory.PAGE_METADATA else 0)
        assert ledger[category] == expected, category
    assert ledger[MemoryCategory.BASES] == n_segments * L * H * d * (8 + 16) * 2
    assert ledger.archive_bytes == sum(ledger[c] for c in per_page) + ledger[MemoryCategory.BASES]


def test_ledger_never_double_counts_borrowed_views(device: torch.device) -> None:
    base = torch.zeros(1024, device=device)
    pinned = torch.zeros(256)
    ledger = MemoryLedger.from_records(
        [
            StorageRecord(MemoryCategory.WINDOW, base),
            StorageRecord(MemoryCategory.COORDINATES, base[10:20]),  # a view of the same storage
            StorageRecord(MemoryCategory.EXACT_PAGES, pinned, used_bytes=256),
        ],
        equivalent_raw_bytes=4096,
        archived_pages=1,
        window_pages=1,
    )
    assert ledger.storage_count == 2
    assert ledger[MemoryCategory.WINDOW] == 4096 and ledger[MemoryCategory.COORDINATES] == 0
    assert ledger[MemoryCategory.EXACT_PAGES] == 256 and ledger[MemoryCategory.RESERVED] == 768
    assert ledger.gpu_bytes == 4096 and ledger.cpu_bytes == 1024 and ledger.total_bytes == 5120
    assert ledger.compression_ratio == 16.0


@pytest.mark.parametrize("policy", [MemoryPolicy.LORE, MemoryPolicy.EXACT_ARCHIVE])
def test_gpu_resident_archive_placement(device: torch.device, policy: MemoryPolicy) -> None:
    memory = _memory(policy, window_pages=4, archive_device="cuda")
    stream = _stream(seed=6)
    for _ in range(12):
        memory.append(stream.page())
    ledger = memory.ledger()
    assert ledger.cpu_bytes == 0 and ledger.archive_bytes > 0
    assert ledger.gpu_bytes == ledger.total_bytes
    session = memory.retrieval(dataclasses.replace(memory.config.default_retrieval(), top_k=2))
    assert len(session.retrieve(0, torch.randn(4, 2, 64, device=device)).page_ids) == 2
    assert memory.read_pages(0, memory.archived_page_ids).keys.is_cuda


def test_rejects_malformed_pages(device: torch.device) -> None:
    memory = _memory()
    good = _stream(seed=7).page()
    with pytest.raises(ValueError):
        memory.append(PageKV(good.keys[:, :, :0], good.values[:, :, :0], good.positions[:, :0]))
    with pytest.raises(ValueError):
        memory.append(PageKV(good.keys, good.values, good.positions[:1]))
    with pytest.raises(ValueError):
        memory.append(PageKV(good.keys[:2], good.values[:2], good.positions))
    too_long = torch.randn(4, 2, 33, 64, device=device)
    with pytest.raises(ValueError):
        memory.append(PageKV(too_long, too_long, mrope_positions(0, 0, 33, 3, device)))
    assert memory.num_pages == 0
