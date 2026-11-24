"""Guarded FP64 QR / SVD primitives."""

from __future__ import annotations

import pytest
import torch

import lore_omni.linalg as linalg
from lore_omni.linalg import ORTHOGONALITY_TOLERANCE, SpectralSolver, merge_qr_r, qr_r, top_energy


@pytest.fixture
def svd_drivers(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """Record (device, driver) of every torch.linalg.svd call."""
    calls: list[tuple[str, str | None]] = []
    original = torch.linalg.svd

    def recording(x, *args, **kwargs):
        calls.append((x.device.type, kwargs.get("driver")))
        return original(x, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", recording)
    return calls


def test_incremental_qr_preserves_gram_and_spectrum(device: torch.device) -> None:
    chunks = [torch.randn(3, 4, 40, 64, device=device, dtype=torch.float64) for _ in range(5)]
    state = qr_r(chunks[0])
    for chunk in chunks[1:]:
        state = merge_qr_r(state, qr_r(chunk))
    stacked = torch.cat(chunks, dim=-2)
    assert state.shape[-2:] == (64, 64)
    gram = stacked.mT @ stacked
    torch.testing.assert_close(state.mT @ state, gram, rtol=1e-10, atol=1e-9)
    torch.testing.assert_close(
        torch.linalg.svdvals(state.cpu()), torch.linalg.svdvals(stacked.cpu()), rtol=1e-10, atol=1e-9
    )


def test_short_pages_keep_their_natural_factor_shape(device: torch.device) -> None:
    factor = qr_r(torch.randn(2, 3, 20, 64, device=device, dtype=torch.float64))
    assert factor.shape[-2:] == (20, 64)  # never zero-padded: gesvda rejects repeated zero singular values


def test_singular_values_use_gesvda_on_full_rank_input(device: torch.device) -> None:
    solver = SpectralSolver()
    factor = qr_r(torch.randn(2, 6, 4, 94, 128, device=device, dtype=torch.float64))
    values = solver.singular_values(factor)
    assert solver.stats.gpu_solves == 1 and solver.stats.cpu_fallbacks == 0
    torch.testing.assert_close(values.cpu(), torch.linalg.svdvals(factor.mT.cpu()), rtol=1e-9, atol=1e-9)


def test_singular_values_fall_back_to_cpu_lapack_never_cuda_gesvd(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, svd_drivers: list
) -> None:
    def failing(x: torch.Tensor) -> torch.Tensor:
        raise torch.linalg.LinAlgError("gesvda failed to converge")

    monkeypatch.setattr(linalg, "_gesvda_values", failing)
    solver = SpectralSolver()
    basis = torch.linalg.qr(torch.randn(64, 4, device=device, dtype=torch.float64)).Q
    rank_deficient = qr_r(torch.randn(2, 3, 50, 4, device=device, dtype=torch.float64) @ basis.mT)
    values = solver.singular_values(rank_deficient)
    assert solver.stats.cpu_fallbacks == 1
    assert values.device.type == "cuda"
    assert torch.all(values[..., 4:] < 1e-8 * values[..., :1])
    assert ("cuda", "gesvd") not in svd_drivers


def test_rank_deficient_input_is_handled_end_to_end(device: torch.device, svd_drivers: list) -> None:
    solver = SpectralSolver()
    basis = torch.linalg.qr(torch.randn(64, 4, device=device, dtype=torch.float64)).Q
    factor = qr_r(torch.randn(2, 3, 50, 4, device=device, dtype=torch.float64) @ basis.mT)
    energy = top_energy(solver.singular_values(factor), (4, 4))
    torch.testing.assert_close(energy, factor.square().sum((-2, -1)), rtol=1e-9, atol=1e-9)
    bases = solver.right_singular_vectors(factor, (2, 4))
    assert [b.shape[-1] for b in bases] == [2, 4]
    assert ("cuda", "gesvd") not in svd_drivers


def test_basis_orthogonality_guard_falls_back_to_cpu(
    device: torch.device, monkeypatch: pytest.MonkeyPatch, svd_drivers: list
) -> None:
    original = torch.linalg.svd

    def corrupt_cuda(x, *args, **kwargs):
        result = original(x, *args, **kwargs)
        if x.is_cuda:
            return torch.return_types.linalg_svd((result.U * 1.01, result.S, result.Vh))
        return result

    monkeypatch.setattr(torch.linalg, "svd", corrupt_cuda)
    solver = SpectralSolver()
    factor = qr_r(torch.randn(2, 3, 2, 80, 32, device=device, dtype=torch.float64))
    key_basis, value_basis = solver.right_singular_vectors(factor, (4, 8))
    assert solver.stats.cpu_fallbacks == 1
    for basis in (key_basis, value_basis):
        assert basis.device.type == "cuda"
        eye = torch.eye(basis.shape[-1], device=device, dtype=basis.dtype)
        assert float((basis.mT @ basis - eye).abs().max()) <= ORTHOGONALITY_TOLERANCE


def test_bases_span_top_right_singular_subspace(device: torch.device) -> None:
    solver = SpectralSolver()
    x = torch.randn(2, 3, 200, 32, device=device, dtype=torch.float64) * torch.linspace(
        3, 0.1, 32, device=device, dtype=torch.float64
    )
    bases = solver.right_singular_vectors(qr_r(x), (4, 6))
    assert solver.stats.gpu_solves == 1
    reference = torch.linalg.svd(x.cpu(), full_matrices=False).Vh.mT.to(device)
    for family, (basis, rank) in enumerate(zip(bases, (4, 6), strict=False)):
        expected = reference[family, ..., :rank]
        # Same subspace: projectors agree.
        torch.testing.assert_close(basis @ basis.mT, expected @ expected.mT, rtol=0, atol=1e-8)


def test_top_energy_uses_one_rank_per_family(device: torch.device) -> None:
    values = torch.arange(10, 0, -1, dtype=torch.float64, device=device).expand(2, 3, 10)
    energy = top_energy(values, (2, 3))
    assert energy[0, 0].item() == 10**2 + 9**2
    assert energy[1, 0].item() == 10**2 + 9**2 + 8**2
