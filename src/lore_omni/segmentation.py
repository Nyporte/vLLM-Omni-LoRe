"""Error-bounded causal segmentation (Sec. 4.2).

A segment ``S`` is summarised, per channel ``(K/V, layer, kv_head)``, by a
:class:`SegmentSpectrum`: the FP64 triangular factor ``R_S`` of the stacked
page matrix ``X_S`` (``R_S^T R_S = X_S^T X_S``) plus three running scalars.
Admitting frame ``t`` needs only singular values of ``R_t``, of the merged
factor ``R~ = qr_R([R_S; R_t])`` and those scalars:

* excess distortion  ``s_ex(S U {t}) = (sum_j E_r(X_j) - E_r(X_{S U t})) / ||X_{S U t}||_F^2``
* marginal drift     ``Delta_t = (E_r(R_S) + E_r(R_t) - E_r(R~)) / ||R_t||_F^2``

Both are ``>= 0`` by Ky Fan's maximum principle. They are averaged over all
channels so the whole cache shares one synchronous cut schedule.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import SegmentationConfig
from .linalg import SpectralSolver, merge_qr_r, qr_r, top_energy

__all__ = [
    "Admission",
    "CutReason",
    "FrameSpectrum",
    "SegmentSpectrum",
    "SegmentationEvent",
    "SpectralSegmenter",
]

_TINY = 1e-30


class CutReason(enum.StrEnum):
    """Why a page did or did not start a new segment."""

    STREAM_START = "stream_start"
    """First page of the stream (no segment to join)."""
    ACCEPT = "accept"
    """Joined the open segment."""
    EXCESS_DISTORTION = "excess_distortion"
    """``s_ex > tau`` or ``Delta_t > tau_Delta``: the subspace shifted."""
    WINDOW_EVICTION_BOUNDARY = "window_eviction_boundary"
    """The window was about to evict a page of the open segment, which had to close first."""


@dataclass(frozen=True)
class SegmentationEvent:
    """One entry of the segmentation trace (one per ingested page under ``lore``).

    ``excess``/``drift`` are the channel-averaged scores of joining the open
    segment (``None`` for the first page of the stream).
    """

    page_id: int
    segment_id: int
    cut: bool
    reason: CutReason
    excess: float | None
    drift: float | None


@dataclass(frozen=True)
class FrameSpectrum:
    """Spectral summary of one page, per channel ``(2, L, H)``."""

    factor: Tensor
    """``(2, L, H, min(P, d), d)`` FP64 ``R_t`` of keys (index 0) and values (index 1)."""
    energy: Tensor
    """``(2, L, H)`` ``E_r(X_t)`` with ``r = r_K`` for keys and ``r_V`` for values."""
    sq_norm: Tensor
    """``(2, L, H)`` ``||X_t||_F^2``."""
    num_tokens: int


@dataclass(frozen=True)
class SegmentSpectrum:
    """Running sufficient statistic of a segment: ``O(d^2)`` per channel for any length."""

    factor: Tensor
    """``(2, L, H, k, d)`` FP64 ``R_S`` (``k = min(tokens, d)``)."""
    energy: Tensor
    """``E_r(X_S)``."""
    energy_sum: Tensor
    """``sum_{j in S} E_r(X_j)``."""
    sq_norm: Tensor
    """``||X_S||_F^2``."""
    num_tokens: int

    @classmethod
    def from_frame(cls, frame: FrameSpectrum) -> SegmentSpectrum:
        return cls(frame.factor, frame.energy, frame.energy, frame.sq_norm, frame.num_tokens)

    def tensors(self) -> tuple[Tensor, ...]:
        return (self.factor, self.energy, self.energy_sum, self.sq_norm)

    def to(self, device: torch.device) -> SegmentSpectrum:
        """The same statistic with every tensor on ``device``."""
        factor, energy, energy_sum, sq_norm = (t.to(device) for t in self.tensors())
        return SegmentSpectrum(factor, energy, energy_sum, sq_norm, self.num_tokens)


@dataclass(frozen=True)
class Admission:
    """Scores of admitting one frame into a segment, and the merged statistic."""

    excess: Tensor
    """Per-channel ``s_ex(S U {t})``, ``(2, L, H)``."""
    drift: Tensor
    """Per-channel ``Delta_t``, ``(2, L, H)``."""
    mean_excess: float
    """Channel average of ``max(s_ex, 0)``."""
    mean_drift: float
    """Channel average of ``max(Delta_t, 0)``."""
    merged: SegmentSpectrum
    """The segment statistic if the frame is accepted."""


class SpectralSegmenter:
    """Stateless scorer; segments own their :class:`SegmentSpectrum`."""

    def __init__(
        self,
        key_rank: int,
        value_rank: int,
        config: SegmentationConfig,
        solver: SpectralSolver | None = None,
    ) -> None:
        self.ranks = (key_rank, value_rank)
        self.config = config
        self.solver = solver or SpectralSolver()

    def measure(self, keys: Tensor, values: Tensor) -> FrameSpectrum:
        """QR-summarise one page (``(L, H, P, d)`` keys and values) in FP64."""
        stacked = torch.stack([keys, values]).to(torch.float64)
        factor = qr_r(stacked)
        energy = top_energy(self.solver.singular_values(factor), self.ranks)
        sq_norm = factor.square().sum(dim=(-2, -1))
        return FrameSpectrum(factor, energy, sq_norm, int(keys.shape[-2]))

    def admit(self, segment: SegmentSpectrum, frame: FrameSpectrum) -> Admission:
        """Score ``frame`` against ``segment`` without mutating either."""
        merged_factor = merge_qr_r(segment.factor, frame.factor)
        merged_energy = top_energy(self.solver.singular_values(merged_factor), self.ranks)
        energy_sum = segment.energy_sum + frame.energy
        sq_norm = segment.sq_norm + frame.sq_norm
        excess = (energy_sum - merged_energy) / sq_norm.clamp_min(_TINY)
        drift = (segment.energy + frame.energy - merged_energy) / frame.sq_norm.clamp_min(_TINY)
        mean_excess, mean_drift = torch.stack(
            [excess.clamp_min(0).mean(), drift.clamp_min(0).mean()]
        ).tolist()
        merged = SegmentSpectrum(
            merged_factor, merged_energy, energy_sum, sq_norm, segment.num_tokens + frame.num_tokens
        )
        return Admission(excess, drift, mean_excess, mean_drift, merged)

    def exceeds(self, admission: Admission) -> bool:
        """The causal cut rule: ``s_ex > tau`` or ``Delta_t > tau_Delta``."""
        return (
            admission.mean_excess > self.config.excess_threshold
            or admission.mean_drift > self.config.drift_threshold
        )
