"""Shot-shared low-rank codec (Sec. 4.1) and per-page retrieval statistics.

All functions are pure and batched over arbitrary leading dimensions, so the
same code encodes a page across all layers (``(L, H, P, d)``) and reconstructs
a batch of pages for one layer (``(n, H, P, d)``).

Encoding of a page with shared bases ``B^(K)``, ``B^(V)``::

    Z^(K) = K B^(K)        Z^(V) = V B^(V)                       (Eq. 1)
    O     = rows of K - Z^(K) B^(K)^T with the largest error     (ceil(P/16) rows)
    K_hat = Z^(K) B^(K)^T + O        V_hat = Z^(V) B^(V)^T
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import CodecConfig, KVGeometry, dtype_size
from .linalg import SpectralSolver

__all__ = [
    "EncodedPage",
    "PageStatistics",
    "SegmentLayout",
    "SharedBasis",
    "choose_layout",
    "encode_page",
    "fit_shared_basis",
    "page_statistics",
    "reconstruct_keys",
    "reconstruct_values",
]

VALUE_NORM_EPS = 1e-6
"""Added to the mean value norm before normalising ``w_{t,p}`` (as in the reference scorer)."""
MIN_WEIGHT = 1e-12
"""Floor applied to ``w_{t,p}`` before taking its logarithm."""
RESIDUAL_INDEX_DTYPE = torch.int16


class SegmentLayout(str, enum.Enum):
    """Storage chosen for a closed segment."""

    FACTORED = "factored"
    DENSE = "dense"


def choose_layout(geometry: KVGeometry, codec: CodecConfig, num_pages: int, num_tokens: int) -> SegmentLayout:
    """Dense fallback guard: keep a segment exact if factors would not save bytes.

    Compares, per (layer, kv_head), the bytes the archive would physically store
    (pages padded to ``max_page_tokens``): shared bases + coordinates + key
    residual rows and indices, against the exact K and V pages. Retrieval
    statistics are excluded because both layouts carry them.
    """
    key_rank, value_rank = codec.key_rank, codec.value_rank
    if num_tokens < max(key_rank, value_rank):
        return SegmentLayout.DENSE  # too few tokens to support the requested ranks
    dim, page = geometry.head_dim, geometry.max_page_tokens
    stored = dtype_size(codec.storage_dtype_for(geometry))
    index = dtype_size(RESIDUAL_INDEX_DTYPE)
    factored = (key_rank + value_rank) * dim * stored + num_pages * (
        page * (key_rank + value_rank) * stored + codec.residual_tokens(page) * (dim * stored + index)
    )
    dense = num_pages * 2 * page * dim * geometry.element_size
    return SegmentLayout.DENSE if factored >= dense else SegmentLayout.FACTORED


@dataclass(frozen=True)
class SharedBasis:
    """Orthonormal shot-shared bases ``B_S^(K)`` ``(..., d, r_K)`` and ``B_S^(V)`` ``(..., d, r_V)``."""

    keys: Tensor
    values: Tensor


def fit_shared_basis(
    factor: Tensor, codec: CodecConfig, solver: SpectralSolver, dtype: torch.dtype
) -> SharedBasis:
    """Fit the segment's bases once from its FP64 QR factor ``R_S`` ``(2, L, H, k, d)``.

    The left singular vectors of ``R_S^T`` are the right singular vectors of
    ``X_S``: the basis minimising ``sum_t ||X_t - X_t B B^T||_F^2``.
    """
    key_basis, value_basis = solver.right_singular_vectors(factor, (codec.key_rank, codec.value_rank))
    return SharedBasis(key_basis.to(dtype).contiguous(), value_basis.to(dtype).contiguous())


def _expand(coords: Tensor, basis: Tensor) -> Tensor:
    return coords.float() @ basis.float().mT


def reconstruct_keys(
    coords: Tensor, basis: Tensor, residual_index: Tensor, residual_values: Tensor, dtype: torch.dtype
) -> Tensor:
    """``K_hat = Z^(K) B^(K)^T + O`` with ``O`` scattered from its sparse rows."""
    keys = _expand(coords, basis)
    if residual_index.shape[-1]:
        index = residual_index.long().unsqueeze(-1).expand(*residual_index.shape, keys.shape[-1])
        keys = keys.scatter_add(-2, index, residual_values.float())
    return keys.to(dtype)


def reconstruct_values(coords: Tensor, basis: Tensor, dtype: torch.dtype) -> Tensor:
    """``V_hat = Z^(V) B^(V)^T``."""
    return _expand(coords, basis).to(dtype)


@dataclass(frozen=True)
class PageStatistics:
    """Retrieval statistics precomputed once per page (all ``statistics_dtype``).

    Shapes are ``(..., H, ·)`` with the token axis ``P`` where present.
    """

    mean_key: Tensor
    """Frame-mean (reconstructed) key ``k_hat_bar_t`` ``(..., H, d)``; ``O_t`` included."""
    coord_mean: Tensor
    """Mean scoring coordinate ``z_bar_t`` ``(..., H, r)``."""
    log_weight: Tensor
    """``log w_{t,p}`` from mean-normalised value norms ``(..., H, P)``; ``-inf`` on padding."""
    centered_norm: Tensor
    """``||z_{t,p} - z_bar_t||`` ``(..., H, P)``; zero on padding."""


def _masked_mean(x: Tensor, mask: Tensor | None, dim: int) -> Tensor:
    if mask is None:
        return x.mean(dim)
    total = torch.where(mask, x, torch.zeros((), dtype=x.dtype, device=x.device)).sum(dim)
    return total / mask.sum(dim).clamp_min(1)


def page_statistics(
    mean_keys: Tensor,
    coords: Tensor,
    value_vectors: Tensor,
    mask: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> PageStatistics:
    """Compute :class:`PageStatistics` for pages ``(..., H, P, ·)``.

    Args:
        mean_keys: keys whose token mean is the frame key (reconstructed keys for
            factored pages, exact keys for dense pages).
        coords: scoring coordinates ``z_{t,p}`` (``Z^(K)`` or exact keys).
        value_vectors: ``Z^(V)`` or exact values; only their norms are used
            (``||Z^(V)_p|| = ||V_hat_p||`` because ``B^(V)`` is orthonormal).
        mask: optional ``(..., 1 | H, P)`` validity mask for padded pages.
    """
    token_mask = None if mask is None else mask.unsqueeze(-1)
    mean_key = _masked_mean(mean_keys.float(), token_mask, dim=-2)
    coords = coords.float()
    coord_mean = _masked_mean(coords, token_mask, dim=-2)
    centered = (coords - coord_mean.unsqueeze(-2)).norm(dim=-1)
    norms = value_vectors.float().norm(dim=-1)
    weight = norms / (_masked_mean(norms, mask, dim=-1).unsqueeze(-1) + VALUE_NORM_EPS)
    log_weight = weight.clamp_min(MIN_WEIGHT).log()
    if mask is not None:
        centered = torch.where(mask, centered, torch.zeros((), device=centered.device))
        log_weight = torch.where(mask, log_weight, torch.full((), float("-inf"), device=log_weight.device))
    return PageStatistics(
        mean_key=mean_key.to(dtype),
        coord_mean=coord_mean.to(dtype),
        log_weight=log_weight.to(dtype),
        centered_norm=centered.to(dtype),
    )


@dataclass(frozen=True)
class EncodedPage:
    """Compressed representation of one page across all layers (unpadded)."""

    key_coords: Tensor
    """``Z^(K)`` ``(L, H, P, r_K)``."""
    value_coords: Tensor
    """``Z^(V)`` ``(L, H, P, r_V)``."""
    residual_index: Tensor
    """Token rows of ``O_t`` ``(L, H, R)`` (int16, ascending)."""
    residual_values: Tensor
    """Exact key error on those rows ``(L, H, R, d)``."""
    statistics: PageStatistics


def encode_page(
    keys: Tensor,
    values: Tensor,
    basis: SharedBasis,
    residual_tokens: int,
    storage_dtype: torch.dtype,
    statistics_dtype: torch.dtype = torch.float32,
) -> EncodedPage:
    """Project one page onto its segment's bases and extract the key outlier residual.

    The residual is measured against the reconstruction from *stored-precision*
    coordinates and bases, so ``O_t`` corrects exactly what readers will see.
    """
    key_coords = (keys.float() @ basis.keys.float()).to(storage_dtype)
    value_coords = (values.float() @ basis.values.float()).to(storage_dtype)
    lead = keys.shape[:-2]
    if residual_tokens:
        error = keys.float() - _expand(key_coords, basis.keys)
        rows = error.square().sum(-1).topk(residual_tokens, dim=-1).indices.sort(dim=-1).values
        residual_values = error.gather(-2, rows.unsqueeze(-1).expand(*rows.shape, keys.shape[-1]))
        residual_index = rows.to(RESIDUAL_INDEX_DTYPE)
        residual_values = residual_values.to(storage_dtype)
    else:
        residual_index = torch.zeros((*lead, 0), dtype=RESIDUAL_INDEX_DTYPE, device=keys.device)
        residual_values = torch.zeros((*lead, 0, keys.shape[-1]), dtype=storage_dtype, device=keys.device)
    reconstructed = reconstruct_keys(key_coords, basis.keys, residual_index, residual_values, keys.dtype)
    statistics = page_statistics(reconstructed, key_coords, value_coords, dtype=statistics_dtype)
    return EncodedPage(key_coords, value_coords, residual_index, residual_values, statistics)
