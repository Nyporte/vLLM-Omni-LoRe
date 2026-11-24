"""GPU micro-benchmarks on Qwen3-VL-4B geometry (results are printed in the pytest summary)."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable

import pytest
import torch
from benchmarks import report
from reference import reference_calibrated_scores
from streams import QWEN3_VL_4B, ShotStream

from lore_omni import CodecConfig, KVGeometry, MemoryConfig, RetrievalConfig, StreamingKVMemory
from lore_omni.retrieval import CandidateBank, calibrated_potentials, group_queries

GEOMETRY = KVGeometry(**QWEN3_VL_4B, dtype=torch.bfloat16)
WINDOW = 8
UNITS = 40


def _cuda_ms(fn: Callable[[], object], repeat: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


@pytest.fixture(scope="module")
def ingested() -> tuple[StreamingKVMemory, list[float]]:
    memory = StreamingKVMemory(GEOMETRY, MemoryConfig(window_pages=WINDOW, codec=CodecConfig(8, 16)))
    stream = ShotStream.power_law(GEOMETRY, seed=0)
    pages = stream.shots([14, 16, 10])
    latencies = []
    for page in pages:
        torch.cuda.synchronize()
        start = time.perf_counter()
        memory.append(page)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1e3)
    return memory, latencies


def test_ingest_latency_per_unit(ingested: tuple[StreamingKVMemory, list[float]]) -> None:
    memory, latencies = ingested
    steady = latencies[WINDOW + 1 :]  # every step segments one unit and encodes one evicted unit
    median = statistics.median(steady)
    report("ingest: segmentation + eviction encode / unit (median)", f"{median:.1f} ms")
    report("ingest: max / unit", f"{max(steady):.1f} ms")
    stats = memory.stats()
    report(
        "ingest: solver GPU solves / CPU fallbacks",
        f"{stats['solver_gpu_solves']} / {stats['solver_cpu_fallbacks']}",
    )
    assert stats["solver_cpu_fallbacks"] == 0  # full-rank KV stays on the gesvda fast path
    assert median < 1000.0


def test_retrieval_and_reconstruction_latency_per_layer(
    ingested: tuple[StreamingKVMemory, list[float]], device: torch.device
) -> None:
    memory, _ = ingested
    archived = memory.archived_page_ids
    assert len(archived) == UNITS - WINDOW
    queries = torch.randn(
        32, 24, 128, device=device, dtype=torch.bfloat16
    )  # 32 query heads, 24 question tokens
    session = memory.retrieval(RetrievalConfig(top_k=8, smoothing_start_layer=None))
    score_ms = _cuda_ms(lambda: session.score(20, queries))
    retrieve = session.retrieve(20, queries)
    read_ms = _cuda_ms(lambda: memory.read_pages(20, retrieve.page_ids))
    context_ms = _cuda_ms(lambda: memory.attention_context(20, retrieve.page_ids))
    reference_ms = _cuda_ms(lambda: reference_calibrated_scores(memory, 20, queries, archived), repeat=2)
    report(
        f"retrieval: calibrated scoring / layer ({len(archived)} archived units, host archive)",
        f"{score_ms:.2f} ms",
    )
    report("retrieval: per-page reference loop / layer", f"{reference_ms:.2f} ms")
    report("retrieval: reconstruct top-8 units / layer", f"{read_ms:.2f} ms")
    report("retrieval: assemble sink + top-8 + window / layer", f"{context_ms:.2f} ms")
    assert score_ms * 5 < reference_ms


def test_scoring_throughput_one_hour_archive(device: torch.device) -> None:
    """Scoring kernel alone on a synthetic one-hour Qwen3-VL-4B bank (0.5 FPS, 2 frames/unit -> 900 units)."""
    units, segments, heads, tokens, rank, dim = 900, 40, 8, 94, 8, 128
    bank = CandidateBank(
        page_ids=torch.arange(units, device=device),
        num_tokens=torch.full((units,), tokens, device=device),
        mean_key=torch.randn(units, heads, dim, device=device),
        coords=torch.randn(units, heads, tokens, rank, device=device, dtype=torch.bfloat16),
        coord_mean=torch.randn(units, heads, rank, device=device),
        log_weight=torch.randn(units, heads, tokens, device=device),
        centered_norm=torch.rand(units, heads, tokens, device=device),
        bases=torch.linalg.qr(torch.randn(segments, heads, dim, rank, device=device)).Q.to(torch.bfloat16),
        segment_index=torch.arange(units, device=device) * segments // units,
    )
    queries = group_queries(torch.randn(32, 24, dim, device=device), heads)
    ms = _cuda_ms(lambda: calibrated_potentials(queries, bank).softmax(0).mean((1, 2, 3)))
    report("retrieval: scoring kernel / layer (900-unit, 1 h archive)", f"{ms:.2f} ms")
    report("retrieval: scoring kernel / question (x36 layers)", f"{ms * 36:.1f} ms")
    assert ms < 250.0
