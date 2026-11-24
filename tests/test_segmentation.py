"""Error-bounded causal segmentation: Ky Fan invariants and cut behaviour."""

from __future__ import annotations

import torch
from streams import ShotStream

from lore_omni import (
    CodecConfig,
    CutReason,
    KVGeometry,
    MemoryConfig,
    PageKV,
    SegmentationConfig,
    SpectralSegmenter,
    StreamingKVMemory,
)
from lore_omni.segmentation import SegmentSpectrum

GEOMETRY = KVGeometry(num_layers=3, num_kv_heads=2, head_dim=64, max_page_tokens=48, dtype=torch.float32)
RANKS = (8, 16)


def _segmenter() -> SpectralSegmenter:
    return SpectralSegmenter(*RANKS, SegmentationConfig())


def _accumulate(segmenter: SpectralSegmenter, pages: list[PageKV]) -> tuple[SegmentSpectrum, list]:
    spectrum = SegmentSpectrum.from_frame(segmenter.measure(pages[0].keys, pages[0].values))
    admissions = []
    for page in pages[1:]:
        admission = segmenter.admit(spectrum, segmenter.measure(page.keys, page.values))
        admissions.append(admission)
        spectrum = admission.merged
    return spectrum, admissions


def test_ky_fan_scores_are_nonnegative(device: torch.device) -> None:
    segmenter = _segmenter()
    stream = ShotStream.power_law(GEOMETRY, seed=1)
    pages = [stream.page() for _ in range(4)] + stream.shots([1, 3])
    _, admissions = _accumulate(segmenter, pages)
    for admission in admissions:
        assert admission.excess.shape == (2, GEOMETRY.num_layers, GEOMETRY.num_kv_heads)
        assert float(admission.excess.min()) >= -1e-10
        assert float(admission.drift.min()) >= -1e-10
        assert admission.mean_excess >= 0 and admission.mean_drift >= 0


def test_excess_distortion_splits_shared_basis_error_exactly(device: torch.device) -> None:
    """Eq. (4): ||X_S - X_S B B^T||^2 = sum_j per-frame SVD error + s_ex ||X_S||^2."""
    segmenter = _segmenter()
    pages = ShotStream.power_law(GEOMETRY, seed=2).shots([3, 2])
    spectrum, admissions = _accumulate(segmenter, pages)
    excess = admissions[-1].excess
    for family, rank in enumerate(RANKS):
        frames = [(p.keys if family == 0 else p.values).double().cpu() for p in pages]
        stacked = torch.cat(frames, dim=-2)
        _, values, vh = torch.linalg.svd(stacked, full_matrices=False)
        basis = vh.mT[..., :rank]
        shared_error = (stacked - stacked @ basis @ basis.mT).square().sum((-2, -1))
        per_frame = sum(
            f.square().sum((-2, -1)) - torch.linalg.svdvals(f)[..., :rank].square().sum(-1) for f in frames
        )
        expected = per_frame + excess[family].cpu() * stacked.square().sum((-2, -1))
        torch.testing.assert_close(shared_error, expected, rtol=1e-8, atol=1e-6)
    torch.testing.assert_close(
        spectrum.sq_norm[0].cpu(),
        torch.cat([p.keys for p in pages], -2).double().square().sum((-2, -1)).cpu(),
    )


def test_identical_subspace_frames_have_zero_excess(device: torch.device) -> None:
    segmenter = _segmenter()
    pages = ShotStream.low_rank(GEOMETRY, *RANKS, seed=3).shots([6])
    _, admissions = _accumulate(segmenter, pages)
    for admission in admissions:
        assert float(admission.excess.abs().max()) < 1e-9
        assert float(admission.drift.abs().max()) < 1e-9
        assert not segmenter.exceeds(admission)


def test_scores_are_averaged_over_all_channels(device: torch.device) -> None:
    """A subspace jump confined to some layers is diluted by the synchronous average."""
    segmenter = _segmenter()
    stream = ShotStream.low_rank(GEOMETRY, *RANKS, noise=1e-3, seed=4)
    first = stream.page()
    stream.new_shot()
    jump = stream.page()
    partial = PageKV(first.keys.clone(), first.values.clone(), first.positions)
    partial.keys[0], partial.values[0] = jump.keys[0], jump.values[0]  # only layer 0 jumps
    base = SegmentSpectrum.from_frame(segmenter.measure(first.keys, first.values))
    full = segmenter.admit(base, segmenter.measure(jump.keys, jump.values))
    part = segmenter.admit(base, segmenter.measure(partial.keys, partial.values))
    assert abs(part.mean_drift - full.mean_drift / GEOMETRY.num_layers) < 0.05 * full.mean_drift
    assert part.mean_drift == float(part.drift.clamp_min(0).mean())


def _lore_memory(window_pages: int) -> StreamingKVMemory:
    return StreamingKVMemory(GEOMETRY, MemoryConfig(window_pages=window_pages, codec=CodecConfig(*RANKS)))


def test_cuts_exactly_at_shot_transitions_and_nowhere_else(device: torch.device) -> None:
    lengths = [7, 9, 6]
    memory = _lore_memory(window_pages=32)
    for page in ShotStream.low_rank(GEOMETRY, *RANKS, noise=0.02, seed=5).shots(lengths):
        memory.append(page)
    trace = memory.segmentation_trace
    boundaries = {0, 7, 16}
    assert [e.page_id for e in trace if e.cut] == sorted(boundaries)
    assert trace[0].reason is CutReason.STREAM_START
    for event in trace[1:]:
        if event.page_id in boundaries:
            assert event.reason is CutReason.EXCESS_DISTORTION
            assert event.drift is not None and event.drift > 0.5  # sharp: far above tau_Delta
        else:
            assert event.reason is CutReason.ACCEPT
            assert event.excess is not None and event.excess < 0.01
            assert event.drift is not None and event.drift < 0.01
    assert [e.segment_id for e in trace] == [0] * 7 + [1] * 9 + [2] * 6


def test_window_eviction_seals_open_segment_before_any_page_leaves(device: torch.device) -> None:
    memory = _lore_memory(window_pages=6)
    for page in ShotStream.low_rank(GEOMETRY, *RANKS, noise=0.02, seed=6).shots([20]):
        memory.append(page)
    trace = memory.segmentation_trace
    cuts = [(e.page_id, e.reason) for e in trace if e.cut]
    assert cuts == [(0, CutReason.STREAM_START)] + [
        (p, CutReason.WINDOW_EVICTION_BOUNDARY) for p in (6, 12, 18)
    ]
    forced = [e for e in trace if e.reason is CutReason.WINDOW_EVICTION_BOUNDARY]
    assert all(e.excess is not None and e.excess < 0.01 for e in forced)  # scores are still traced
    info = memory.archive.segments()  # type: ignore[attr-defined]
    assert [len(s.page_ids) for s in info] == [6, 6, 6, 2]
