"""Shot-shared low-rank codec: roundtrip accuracy, residuals, dense fallback, compression."""

from __future__ import annotations

import pytest
import torch
from streams import QWEN3_VL_4B, ShotStream

from lore_omni import CodecConfig, KVGeometry, MemoryCategory, MemoryConfig, SegmentLayout, StreamingKVMemory
from lore_omni.codec import choose_layout, encode_page, fit_shared_basis, reconstruct_keys, reconstruct_values
from lore_omni.linalg import SpectralSolver, merge_qr_r, qr_r


def _segment_factor(pages) -> torch.Tensor:
    factor = None
    for page in pages:
        r = qr_r(torch.stack([page.keys, page.values]).double())
        factor = r if factor is None else merge_qr_r(factor, r)
    return factor


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_rank_roundtrip_is_lossless(device: torch.device, dtype: torch.dtype) -> None:
    geometry = KVGeometry(num_layers=4, num_kv_heads=2, head_dim=64, max_page_tokens=80, dtype=dtype)
    codec = CodecConfig(key_rank=64, value_rank=64)
    pages = ShotStream.power_law(geometry, seed=0).shots([3])
    basis = fit_shared_basis(_segment_factor(pages), codec, SpectralSolver(), dtype)
    for page in pages:
        encoded = encode_page(page.keys, page.values, basis, codec.residual_tokens(80), dtype)
        keys = reconstruct_keys(
            encoded.key_coords, basis.keys, encoded.residual_index, encoded.residual_values, dtype
        )
        values = reconstruct_values(encoded.value_coords, basis.values, dtype)
        assert float((keys - page.keys).abs().max()) < 1e-3
        assert float((values - page.values).abs().max()) < 1e-3


def test_key_residual_corrects_the_highest_error_tokens(device: torch.device) -> None:
    geometry = KVGeometry(num_layers=2, num_kv_heads=2, head_dim=64, max_page_tokens=94, dtype=torch.float32)
    codec = CodecConfig(key_rank=8, value_rank=16)
    pages = ShotStream.power_law(geometry, seed=1).shots([4])
    basis = fit_shared_basis(_segment_factor(pages), codec, SpectralSolver(), torch.float32)
    page = pages[0]
    count = codec.residual_tokens(94)
    assert count == 6  # ceil(94 / 16)
    encoded = encode_page(page.keys, page.values, basis, count, torch.float32)
    projected = encoded.key_coords @ basis.keys.mT
    error = (page.keys - projected).square().sum(-1)
    expected = error.topk(count, dim=-1).indices.sort(-1).values
    assert torch.equal(encoded.residual_index.long(), expected)
    keys = reconstruct_keys(
        encoded.key_coords, basis.keys, encoded.residual_index, encoded.residual_values, torch.float32
    )
    rows = expected.unsqueeze(-1).expand(*expected.shape, 64)
    torch.testing.assert_close(keys.gather(-2, rows), page.keys.gather(-2, rows), rtol=1e-5, atol=1e-5)
    assert (keys - page.keys).square().sum() < (projected - page.keys).square().sum()


def test_dense_fallback_guard_rule() -> None:
    geometry = KVGeometry(num_layers=1, num_kv_heads=1, head_dim=128, max_page_tokens=94, dtype=torch.float16)
    codec = CodecConfig(key_rank=8, value_rank=16)
    assert choose_layout(geometry, codec, num_pages=1, num_tokens=94) is SegmentLayout.FACTORED
    assert choose_layout(geometry, codec, num_pages=1, num_tokens=12) is SegmentLayout.DENSE  # < r_V tokens
    tiny = KVGeometry(num_layers=1, num_kv_heads=1, head_dim=128, max_page_tokens=12, dtype=torch.float16)
    # Per (layer, head), fp16: bases (r_K + r_V) * 128 * 2 + coords 12 * (r_K + r_V) * 2 + 1 residual row (256 + 2)
    # vs. exact 2 * 12 * 128 * 2 = 6144 B.
    # K8/V12: 5120 + 480 + 258 = 5858 B < 6144 B -> factored
    assert choose_layout(tiny, CodecConfig(8, 12), num_pages=1, num_tokens=12) is SegmentLayout.FACTORED
    # K12/V12: 6144 + 576 + 258 = 6978 B >= 6144 B -> dense
    assert choose_layout(tiny, CodecConfig(12, 12), num_pages=1, num_tokens=12) is SegmentLayout.DENSE
    # Sharing amortises the bases: the same segment with 2 pages is factored.
    assert choose_layout(tiny, CodecConfig(12, 12), num_pages=2, num_tokens=24) is SegmentLayout.FACTORED


def test_tiny_segments_are_kept_exact(device: torch.device) -> None:
    geometry = KVGeometry(num_layers=2, num_kv_heads=2, head_dim=64, max_page_tokens=6, dtype=torch.float16)
    memory = StreamingKVMemory(geometry, MemoryConfig(window_pages=1, codec=CodecConfig(8, 16)))
    pages = ShotStream.power_law(geometry, seed=2).shots([5])
    for page in pages:
        memory.append(page)
    archive = memory.archive
    # Window of one page: every page is its own segment; the four sealed ones are too small to factor.
    assert archive.stats()["dense_segments"] == 4 and archive.stats()["factored_pages"] == 0
    for page_id in memory.archived_page_ids:
        assert archive.page_layout(page_id) is SegmentLayout.DENSE  # type: ignore[attr-defined]
        for layer in range(2):
            block = memory.read_pages(layer, [page_id])
            assert torch.equal(block.keys, pages[page_id].keys[layer])
            assert torch.equal(block.values, pages[page_id].values[layer])
    ledger = memory.ledger()
    assert ledger[MemoryCategory.COORDINATES] == 0 and ledger[MemoryCategory.BASES] == 0
    assert ledger[MemoryCategory.EXACT_PAGES] > 0


def _oracle_error(segment: list[torch.Tensor], subset: list[torch.Tensor], rank: int) -> float:
    """Squared error on ``subset`` of the segment's optimal rank-r shared basis (no residual)."""
    gram = sum(f.double().mT @ f.double() for f in segment)
    basis = torch.linalg.eigh(gram).eigenvectors[..., -rank:]
    return sum(float((f.double() - f.double() @ basis @ basis.mT).square().sum()) for f in subset)


def test_low_rank_compression_on_qwen3_vl_4b_geometry(device: torch.device) -> None:
    """Realistic geometry (L=36, H_kv=8, P=94, d=128, K8/V16): >5x archive at near-oracle error."""
    geometry = KVGeometry(**QWEN3_VL_4B, dtype=torch.bfloat16)
    codec = CodecConfig(key_rank=8, value_rank=16)
    memory = StreamingKVMemory(geometry, MemoryConfig(window_pages=8, codec=codec))
    stream = ShotStream.power_law(geometry, key_alpha=1.0, value_alpha=0.6, seed=3)
    pages = stream.shots([18, 22])
    for page in pages:
        memory.append(page)

    ledger = memory.ledger()
    assert memory.archived_page_ids == tuple(range(32))
    assert memory.archive.stats()["factored_pages"] == 32
    assert ledger.compression_ratio is not None and ledger.compression_ratio > 5.0
    assert ledger.equivalent_raw_bytes == 32 * geometry.raw_kv_bytes(94)

    segments = [s for s in memory.archive.segments() if s.page_ids[0] < 32]  # type: ignore[attr-defined]
    key_err = key_oracle = value_err = value_oracle = key_norm = value_norm = 0.0
    for segment in segments:
        ids = [p for p in segment.page_ids if p < 32]
        key_oracle += _oracle_error(
            [pages[p].keys for p in segment.page_ids], [pages[p].keys for p in ids], 8
        )
        value_oracle += _oracle_error(
            [pages[p].values for p in segment.page_ids], [pages[p].values for p in ids], 16
        )
        for layer in range(geometry.num_layers):
            block = memory.read_pages(layer, ids)
            exact_k = torch.cat([pages[p].keys[layer] for p in ids], dim=-2).float()
            exact_v = torch.cat([pages[p].values[layer] for p in ids], dim=-2).float()
            key_err += float((block.keys.float() - exact_k).square().sum())
            value_err += float((block.values.float() - exact_v).square().sum())
            key_norm += float(exact_k.square().sum())
            value_norm += float(exact_v.square().sum())
    key_rel, value_rel = (key_err / key_norm) ** 0.5, (value_err / value_norm) ** 0.5
    key_opt_rel, value_opt_rel = (key_oracle / key_norm) ** 0.5, (value_oracle / value_norm) ** 0.5
    # The shared basis is the segment's optimum; the sparse residual pushes keys below it.
    assert key_rel < key_opt_rel
    assert value_rel < value_opt_rel * 1.02 + 0.01
    assert key_rel < 0.30 and value_rel < 0.75
    from benchmarks import report

    report("codec K8/V16 archive compression (Qwen3-VL-4B)", f"{ledger.compression_ratio:.2f}x")
    report("codec relative error K / oracle K", f"{key_rel:.4f} / {key_opt_rel:.4f}")
    report("codec relative error V / oracle V", f"{value_rel:.4f} / {value_opt_rel:.4f}")
