"""Calibrated patch-level retrieval: parity with the reference scorer and behavioural checks."""

from __future__ import annotations

import math

import pytest
import torch
from reference import reference_calibrated_scores, reference_mean_key_scores, reference_potentials
from streams import ShotStream, mrope_positions

from lore_omni import (
    CodecConfig,
    KVGeometry,
    MemoryConfig,
    MemoryPolicy,
    PageKV,
    RetrievalConfig,
    SegmentLayout,
    StreamingKVMemory,
)
from lore_omni.retrieval import select_pages

GEOMETRY = KVGeometry(num_layers=3, num_kv_heads=2, head_dim=64, max_page_tokens=40, dtype=torch.float16)


def _populated(policy: MemoryPolicy, seed: int = 0, **kwargs) -> StreamingKVMemory:
    memory = StreamingKVMemory(
        GEOMETRY, MemoryConfig(policy=policy, window_pages=5, codec=CodecConfig(8, 16), **kwargs)
    )
    stream = ShotStream.power_law(GEOMETRY, seed=seed)
    tokens = [40, 36, 40, 40, 23, 40, 40, 31, 40, 40, 40, 38, 40, 40, 40, 40, 29, 40, 40, 40, 40, 40]
    for index, count in enumerate(tokens):
        if index in (7, 15):
            stream.new_shot()
        memory.append(stream.page(tokens=count))
    return memory


def _calibrated(**overrides) -> RetrievalConfig:
    """Calibrated scoring without layer smoothing unless requested."""
    return RetrievalConfig(**{"smoothing_start_layer": None, **overrides})


@pytest.mark.parametrize("policy", [MemoryPolicy.LORE, MemoryPolicy.EXACT_ARCHIVE])
@pytest.mark.parametrize("include_window", [False, True])
def test_vectorized_scorer_matches_reference(
    device: torch.device, policy: MemoryPolicy, include_window: bool
) -> None:
    memory = _populated(policy)
    config = _calibrated(include_window=include_window, max_chunk_elements=4096)  # force several chunks
    session = memory.retrieval(config)
    expected_ids = memory.archived_page_ids + (memory.window_page_ids if include_window else ())
    assert session.candidate_page_ids == expected_ids
    if policy is MemoryPolicy.LORE:
        layouts = {memory.archive.page_layout(p) for p in memory.archived_page_ids}  # type: ignore[attr-defined]
        assert SegmentLayout.FACTORED in layouts
    for layer in range(GEOMETRY.num_layers):
        queries = torch.randn(4, 3, 64, device=device) * 2
        scores = session.score(layer, queries)
        expected = reference_calibrated_scores(memory, layer, queries, expected_ids)
        torch.testing.assert_close(scores, expected, rtol=2e-4, atol=1e-6)
        assert float(scores.sum()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("value_weighting", [False, True])
@pytest.mark.parametrize("rms_calibration", [False, True])
def test_score_ablations_match_reference(
    device: torch.device, value_weighting: bool, rms_calibration: bool
) -> None:
    memory = _populated(MemoryPolicy.LORE, seed=1)
    config = _calibrated(value_weighting=value_weighting, rms_calibration=rms_calibration)
    queries = torch.randn(4, 2, 64, device=device)
    scores = memory.retrieval(config).score(1, queries)
    potentials = reference_potentials(
        memory,
        1,
        queries,
        memory.archived_page_ids,
        value_weighting=value_weighting,
        rms_calibration=rms_calibration,
    )
    torch.testing.assert_close(scores, potentials.softmax(0).mean((1, 2, 3)), rtol=2e-4, atol=1e-6)


@pytest.mark.parametrize("policy", [MemoryPolicy.LORE, MemoryPolicy.EXACT_ARCHIVE])
def test_mean_key_mode_matches_rekv_reference(device: torch.device, policy: MemoryPolicy) -> None:
    memory = _populated(policy, seed=2)
    session = memory.retrieval(RetrievalConfig.rekv(top_k=4))
    queries = torch.randn(4, 3, 64, device=device)
    scores = session.score(0, queries)
    expected = reference_mean_key_scores(memory, 0, queries, memory.archived_page_ids)
    torch.testing.assert_close(scores, expected, rtol=1e-4, atol=1e-4)
    result = session.retrieve(0, queries)
    top = expected.topk(4).indices.sort().values.tolist()
    assert result.page_ids == tuple(memory.archived_page_ids[i] for i in top)


def test_deep_layer_ema_smoothing(device: torch.device) -> None:
    memory = _populated(MemoryPolicy.LORE, seed=3)
    queries = [torch.randn(4, 2, 64, device=device) for _ in range(3)]
    raw = memory.retrieval(_calibrated())
    raw_scores = [raw.score(layer, q) for layer, q in enumerate(queries)]
    smoothed = memory.retrieval(_calibrated(smoothing_start_layer=1, smoothing_alpha=0.25))
    out = [smoothed.score(layer, q) for layer, q in enumerate(queries)]
    torch.testing.assert_close(out[0], raw_scores[0])  # below the start layer: unsmoothed
    expected = raw_scores[0]
    for layer in (1, 2):
        expected = 0.25 * raw_scores[layer] + 0.75 * expected  # EMA over the smoothed previous layer
        torch.testing.assert_close(out[layer], expected)
    # The paper's defaults: smoothing from layer 8 (0-indexed) with weight 0.5.
    assert (RetrievalConfig().smoothing_start_layer, RetrievalConfig().smoothing_alpha) == (8, 0.5)
    # A skipped layer breaks the chain: no smoothing against a non-adjacent layer.
    gap = memory.retrieval(_calibrated(smoothing_start_layer=0))
    gap.score(0, queries[0])
    torch.testing.assert_close(gap.score(2, queries[2]), raw_scores[2])


def test_selection_respects_top_k_budget_and_chronology() -> None:
    scores = torch.tensor([0.1, 0.9, 0.3, 0.8, 0.5, 0.7])
    ids, tokens = (10, 11, 12, 13, 14, 15), (40, 40, 10, 50, 40, 20)
    assert select_pages(ids, scores, tokens, top_k=3, token_budget=None) == (11, 13, 15)
    # By score: 11 (40) and 13 (50) fit in 100; 15 (20) and 14 (40) would overflow and are
    # skipped; the smaller 12 (10) still fits.
    assert select_pages(ids, scores, tokens, top_k=10, token_budget=100) == (11, 12, 13)
    assert select_pages(ids, scores, tokens, top_k=2, token_budget=100) == (11, 13)
    assert select_pages(ids, scores, tokens, top_k=3, token_budget=5) == ()


def test_session_retrieval_contract(device: torch.device) -> None:
    memory = _populated(MemoryPolicy.LORE, seed=4)
    archived = memory.archived_page_ids
    everything = memory.retrieval(RetrievalConfig(top_k=len(archived)))
    result = everything.retrieve(0, torch.randn(4, 2, 64, device=device))
    assert result.page_ids == archived and result.scores is None  # all fit: scoring skipped
    budgeted = memory.retrieval(RetrievalConfig(top_k=5, token_budget=150))
    for layer in range(GEOMETRY.num_layers):
        result = budgeted.retrieve(layer, torch.randn(4, 2, 64, device=device))
        assert result.scores is not None and len(result.scores) == len(archived)
        assert 0 < len(result.page_ids) <= 5
        assert list(result.page_ids) == sorted(result.page_ids)
        assert sum(memory.page_tokens(p) for p in result.page_ids) <= 150
        context = memory.attention_context(layer, result.page_ids)
        assert context.page_ids == tuple(sorted(set(result.page_ids) | set(memory.window_page_ids)))
    stale = memory.retrieval()
    memory.append(ShotStream.power_law(GEOMETRY, seed=9).page())
    with pytest.raises(RuntimeError):
        stale.retrieve(0, torch.randn(4, 2, 64, device=device))


# --------------------------------------------------------------------------- needle vs. distractors
NEEDLE, SINK, CLUTTER = 3, 5, 7


def _needle_stream(device: torch.device, *, pages: int = 24) -> tuple[KVGeometry, list[PageKV], torch.Tensor]:
    """Frames in one 8-dim channel subspace with equal frame-mean keys.

    * needle  — one patch strongly aligned with the query, ordinary value norm;
    * sink    — one patch aligned even more strongly, near-zero value norm (a visual sink);
    * clutter — every patch has a large key spread (high variance, no question-specific match).
    """
    dim, tokens, rank = 32, 16, 8
    geometry = KVGeometry(
        num_layers=1, num_kv_heads=1, head_dim=dim, max_page_tokens=tokens, dtype=torch.float32
    )
    g = torch.Generator(device=device).manual_seed(0)
    axes = torch.linalg.qr(torch.randn(dim, rank, generator=g, device=device)).Q  # shared key/value subspace
    direction = torch.zeros(rank, device=device)
    direction[0] = 1.0
    mean = torch.zeros(rank, device=device)
    mean[1] = 2.0  # common frame mean, orthogonal to the query
    out = []
    for index in range(pages):
        coeff = 0.5 * torch.randn(tokens, rank, generator=g, device=device)
        values = torch.randn(tokens, rank, generator=g, device=device)
        if index == NEEDLE:
            coeff[0] += 11.0 * direction
        elif index == SINK:
            coeff[0] += 16.0 * direction
            values[0] *= 1e-6
        elif index == CLUTTER:
            coeff = 13.0 * torch.randn(tokens, rank, generator=g, device=device)
        coeff = coeff - coeff.mean(0) + mean  # identical frame means -> identical ReKV mean logits
        keys = (coeff @ axes.T).reshape(1, 1, tokens, dim)
        value_rows = (values @ axes.T).reshape(1, 1, tokens, dim)
        out.append(PageKV(keys, value_rows, mrope_positions(index, index * tokens, tokens, 3, device)))
    query = (math.sqrt(dim) * axes @ direction).reshape(1, 1, dim)
    return geometry, out, query


@pytest.mark.parametrize("policy", [MemoryPolicy.LORE, MemoryPolicy.EXACT_ARCHIVE])
def test_calibration_separates_needle_from_sink_and_clutter(
    device: torch.device, policy: MemoryPolicy
) -> None:
    geometry, pages, query = _needle_stream(device)
    memory = StreamingKVMemory(
        geometry, MemoryConfig(policy=policy, window_pages=12, codec=CodecConfig(8, 8))
    )
    for page in pages:
        memory.append(page)
    assert set(memory.archived_page_ids) >= {NEEDLE, SINK, CLUTTER}
    if policy is MemoryPolicy.LORE:
        assert memory.archive.page_layout(NEEDLE) is SegmentLayout.FACTORED  # type: ignore[attr-defined]

    def ranking(**flags) -> list[int]:
        scores = memory.retrieval(_calibrated(**flags)).score(0, query)
        return [memory.archived_page_ids[i] for i in scores.argsort(descending=True).tolist()]

    calibrated = ranking()
    assert calibrated[0] == NEEDLE
    # Raw attention mass is captured by the low-value sink patch...
    assert ranking(value_weighting=False, rms_calibration=False)[0] == SINK
    # ...value weighting removes the sink, but the high-variance clutter frame then wins;
    assert ranking(value_weighting=True, rms_calibration=False)[0] == CLUTTER
    # ...only the RMS envelope recovers the needle. Mean-key ReKV cannot separate the frames at all.
    rekv = memory.retrieval(RetrievalConfig.rekv()).score(0, query)
    assert float(rekv.max() - rekv.min()) < 1e-3 * float(rekv.abs().max() + 1)
    # In the calibrated ranking the distractors fall behind the needle.
    assert calibrated.index(SINK) > 0 and calibrated.index(CLUTTER) > 0
