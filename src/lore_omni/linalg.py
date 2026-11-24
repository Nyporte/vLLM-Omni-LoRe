"""Numerically guarded FP64 QR / SVD primitives.

All spectral work of LoRe runs on ``d x d`` (or smaller) upper-triangular QR
factors ``R`` with ``R^T R = X^T X``: their singular values and right singular
vectors are exactly those of the stacked page matrix ``X``.

cuSOLVER policy
---------------
Batched SVDs use ``driver="gesvda"``, the only CUDA driver that is fast on
large batches of small FP64 matrices (the default batched solver is two orders
of magnitude slower). ``gesvda`` refuses to converge on rank-deficient or
ill-conditioned inputs; in that case — or when a basis fails the finiteness /
orthogonality guard — the batch is recomputed with CPU LAPACK. The CUDA
``gesvd`` driver is never used: it can raise ``CUSOLVER_STATUS_INTERNAL_ERROR``
and permanently poison the CUDA context.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

__all__ = ["ORTHOGONALITY_TOLERANCE", "SolverStats", "SpectralSolver", "merge_qr_r", "qr_r", "top_energy"]

logger = logging.getLogger(__name__)

ORTHOGONALITY_TOLERANCE = 2e-5
"""Maximum ``|B^T B - I|`` accepted for a fitted orthonormal basis."""


def qr_r(x: Tensor) -> Tensor:
    """Batched upper-triangular factor ``R`` (``min(m, n) x n``) of ``x`` (``... x m x n``)."""
    return torch.linalg.qr(x, mode="r").R


def merge_qr_r(top: Tensor, bottom: Tensor) -> Tensor:
    """``qr_R([top; bottom])``: the factor of the row-stacked matrices (Eq. 3)."""
    return qr_r(torch.cat([top, bottom], dim=-2))


def top_energy(singular_values: Tensor, ranks: Sequence[int]) -> Tensor:
    """Ky Fan energy ``E_r = sum_{i <= r} sigma_i^2`` per family along dim 0.

    Args:
        singular_values: ``(F, ..., k)`` descending singular values of ``F`` families.
        ranks: one rank per family (e.g. ``(r_K, r_V)``).
    """
    if singular_values.shape[0] != len(ranks):
        raise ValueError("one rank per family is required")
    squared = singular_values.square()
    return torch.stack([squared[i, ..., :rank].sum(-1) for i, rank in enumerate(ranks)])


@dataclass
class SolverStats:
    """Counters exposed for observability."""

    gpu_solves: int = 0
    cpu_fallbacks: int = 0


def _gesvda_values(x: Tensor) -> Tensor:
    # The aten op exposes gesvda without singular vectors (~20% faster than
    # discarding U/V); fall back to the public API if its signature changes.
    try:
        return torch._linalg_svd(x, full_matrices=False, compute_uv=False, driver="gesvda")[1]
    except (AttributeError, TypeError):
        return torch.linalg.svd(x, full_matrices=False, driver="gesvda").S


def _orthogonality_error(basis: Tensor) -> float:
    eye = torch.eye(basis.shape[-1], dtype=basis.dtype, device=basis.device)
    return float((basis.mT @ basis - eye).abs().amax())


class SpectralSolver:
    """Batched singular values and bases of triangular factors, with a CPU fallback."""

    def __init__(self) -> None:
        self.stats = SolverStats()

    def singular_values(self, factor: Tensor) -> Tensor:
        """Descending singular values of each ``R`` in ``factor`` (``... x k x d``)."""
        tall = factor.mT.contiguous()  # d x k with k <= d: gesvda's tall layout
        if tall.is_cuda:
            try:
                values = _gesvda_values(tall)
                if bool(torch.isfinite(values).all()):
                    self.stats.gpu_solves += 1
                    return values
                reason = "non-finite singular values"
            except RuntimeError as error:  # includes torch.linalg.LinAlgError
                reason = str(error).splitlines()[0]
            logger.debug("gesvda singular values fell back to CPU LAPACK: %s", reason)
        self.stats.cpu_fallbacks += 1
        return torch.linalg.svdvals(tall.detach().cpu()).to(factor.device)

    def right_singular_vectors(self, factor: Tensor, ranks: Sequence[int]) -> list[Tensor]:
        """Leading right singular vectors of each family of ``R`` factors.

        Args:
            factor: ``(F, ..., k, d)`` triangular factors of ``F`` families.
            ranks: rank per family; each must not exceed ``k``.

        Returns:
            One ``(..., d, rank)`` orthonormal basis per family, in ``factor``'s dtype.
        """
        if factor.shape[0] != len(ranks):
            raise ValueError("one rank per family is required")
        if max(ranks) > factor.shape[-2]:
            raise ValueError(f"rank {max(ranks)} exceeds the factor's row count {factor.shape[-2]}")
        tall = factor.mT.contiguous()
        if tall.is_cuda:
            try:
                left = torch.linalg.svd(tall, full_matrices=False, driver="gesvda").U
                bases = [left[i, ..., :rank] for i, rank in enumerate(ranks)]
                worst = max(_orthogonality_error(b) for b in bases)
                if all(bool(torch.isfinite(b).all()) for b in bases) and worst <= ORTHOGONALITY_TOLERANCE:
                    self.stats.gpu_solves += 1
                    return [b.contiguous() for b in bases]
                reason = f"orthogonality guard failed (max |B^T B - I| = {worst:.2e})"
            except RuntimeError as error:
                reason = str(error).splitlines()[0]
            logger.info("gesvda basis fit fell back to CPU LAPACK: %s", reason)
        self.stats.cpu_fallbacks += 1
        left = torch.linalg.svd(tall.detach().cpu(), full_matrices=False).U.to(factor.device)
        bases = [left[i, ..., :rank].contiguous() for i, rank in enumerate(ranks)]
        worst = max(_orthogonality_error(b) for b in bases)
        if worst > ORTHOGONALITY_TOLERANCE:
            raise FloatingPointError(f"CPU LAPACK basis is not orthonormal (max |B^T B - I| = {worst:.2e})")
        return bases
