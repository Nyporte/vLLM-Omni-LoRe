"""Calibrated patch-level retrieval in low-rank space (Sec. 4.3).

For one pre-RoPE query ``q`` (one head, one question token) and frame ``t``::

    l_bar_t   = q . k_hat_bar_t / sqrt(d)                                   (ReKV mean logit)
    a_{t,p}   = q_S . (z_{t,p} - z_bar_t) / sqrt(d),      q_S = q B_S^(K)   (centered patch logits)
    a0_{t,p}  = ||q_S|| ||z_{t,p} - z_bar_t|| / sqrt(d r)                   (isotropic RMS envelope)
    Psi_t(a)  = log (1/P) sum_p w_{t,p} exp(a_{t,p})                        (value-weighted peak bonus)
    u_t       = l_bar_t + [Psi_t(a_t) - Psi_t(a0_t)]_+                      (Eq. 8)

Exact pages (dense fallback, ``exact_archive``, in-window) use the same formula
with ``B = I`` and ``r = d``. Scores are a softmax of ``u_t`` over frames,
averaged over heads and question tokens, and EMA-smoothed across deep layers.

Every candidate page of a layer is scored by a handful of batched kernels —
the query is projected once per segment and gathered per page; no Python loop
runs over pages.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from .codec import page_statistics
from .config import RetrievalConfig, RetrievalMode
from .pages import PageBatch

__all__ = [
    "CandidateBank",
    "CandidateSource",
    "RetrievalResult",
    "RetrievalSession",
    "calibrated_potentials",
    "group_queries",
    "mean_key_scores",
    "select_pages",
]


@dataclass(frozen=True)
class CandidateBank:
    """Scoring inputs for ``N`` candidate pages of one layer (all on the compute device).

    ``coords`` is ``(N, H, P, r)``: low-rank key coordinates ``Z^(K)`` together
    with per-segment ``bases`` ``(S, H, d, r)`` and ``segment_index`` ``(N,)``,
    or exact keys (``r = d``) with ``bases=None``. Patch fields are ``None``
    when only mean-key scoring was requested.
    """

    page_ids: Tensor
    num_tokens: Tensor
    mean_key: Tensor
    coords: Tensor | None = None
    coord_mean: Tensor | None = None
    log_weight: Tensor | None = None
    centered_norm: Tensor | None = None
    bases: Tensor | None = None
    segment_index: Tensor | None = None

    def __len__(self) -> int:
        return int(self.page_ids.shape[0])

    @property
    def has_patches(self) -> bool:
        return self.coords is not None

    @classmethod
    def from_exact_pages(cls, batch: PageBatch, *, with_patches: bool) -> CandidateBank:
        """Bank of exact pages, with statistics computed on the fly (in-window pages)."""
        device = batch.keys.device
        num_tokens = torch.tensor(batch.num_tokens, dtype=torch.int64, device=device)
        mask = torch.arange(batch.keys.shape[-2], device=device) < num_tokens[:, None]
        statistics = page_statistics(batch.keys, batch.keys, batch.values, mask.unsqueeze(1))
        page_ids = torch.tensor(batch.page_ids, dtype=torch.int64, device=device)
        if not with_patches:
            return cls(page_ids, num_tokens, statistics.mean_key)
        return cls(
            page_ids,
            num_tokens,
            statistics.mean_key,
            coords=batch.keys,
            coord_mean=statistics.mean_key,
            log_weight=statistics.log_weight,
            centered_norm=statistics.centered_norm,
        )


def group_queries(queries: Tensor, num_kv_heads: int) -> Tensor:
    """``(num_q_heads, n, d)`` queries to GQA groups ``(H_kv, G, n, d)`` in float32."""
    if queries.dim() != 3:
        raise ValueError(f"queries must be (num_q_heads, n, d), got {tuple(queries.shape)}")
    heads, tokens, dim = queries.shape
    if heads % num_kv_heads:
        raise ValueError(f"{heads} query heads are not a multiple of {num_kv_heads} KV heads")
    return queries.float().reshape(num_kv_heads, heads // num_kv_heads, tokens, dim)


def mean_key_scores(queries: Tensor, bank: CandidateBank) -> Tensor:
    """ReKV score ``sum_heads q_bar . k_bar_t`` per page, ``(N,)``."""
    return torch.einsum("hgd,chd->c", queries.mean(dim=2), bank.mean_key.float())


def calibrated_potentials(
    queries: Tensor,
    bank: CandidateBank,
    *,
    value_weighting: bool = True,
    rms_calibration: bool = True,
    max_chunk_elements: int = 1 << 25,
) -> Tensor:
    """Frame potentials ``u_t`` of Eq. (8) for every page, head and question token.

    Args:
        queries: grouped pre-RoPE queries ``(H, G, n, d)`` (float32).
        bank: candidate pages with patch statistics.
        value_weighting: use ``w_{t,p}``; otherwise uniform weights over valid tokens.
        rms_calibration: subtract ``Psi_t(a0_t)``; otherwise subtract ``log P``
            (the raw peak bonus of Eq. 5).

    Returns:
        ``(N, H, G, n)`` float32 potentials.
    """
    if not bank.has_patches:
        raise ValueError("calibrated scoring needs a bank with patch statistics")
    assert bank.coords is not None and bank.coord_mean is not None
    assert bank.log_weight is not None and bank.centered_norm is not None
    heads, group, tokens, dim = queries.shape
    count, _, max_tokens, rank = bank.coords.shape
    scale = 1.0 / math.sqrt(dim)
    envelope_scale = scale / math.sqrt(rank)
    rows = group * tokens

    mean_logits = torch.einsum("hgnd,chd->chgn", queries, bank.mean_key.float()) * scale
    if bank.bases is not None:
        assert bank.segment_index is not None
        # q_S = q B_S^(K): projected once per segment, gathered per page below.
        projected = torch.einsum("hgnd,shdr->shgnr", queries, bank.bases.float()).reshape(
            -1, heads, rows, rank
        )
    else:
        flat = queries.reshape(1, heads, rows, dim)

    out = torch.empty((count, heads, group, tokens), dtype=torch.float32, device=queries.device)
    chunk = max(1, max_chunk_elements // max(1, heads * rows * max_tokens))
    for start in range(0, count, chunk):
        span = slice(start, min(count, start + chunk))
        q = projected.index_select(0, bank.segment_index[span]) if bank.bases is not None else flat
        logits = q @ bank.coords[span].float().mT  # (c, H, G*n, P)
        centered = (logits - q @ bank.coord_mean[span].float().unsqueeze(-1)) * scale
        log_weight = bank.log_weight[span].float().unsqueeze(2)  # (c, H, 1, P)
        if not value_weighting:
            log_weight = torch.where(torch.isfinite(log_weight), 0.0, float("-inf"))
        bonus = torch.logsumexp(centered + log_weight, dim=-1)
        if rms_calibration:
            envelope = (
                q.norm(dim=-1, keepdim=True) * bank.centered_norm[span].float().unsqueeze(2) * envelope_scale
            )
            bonus = bonus - torch.logsumexp(envelope + log_weight, dim=-1)
        else:
            bonus = bonus - bank.num_tokens[span].float().log().view(-1, 1, 1)
        out[span] = mean_logits[span] + bonus.clamp_min(0).view(-1, heads, group, tokens)
    return out


def select_pages(
    page_ids: Sequence[int],
    scores: Tensor,
    num_tokens: Sequence[int],
    top_k: int,
    token_budget: int | None,
) -> tuple[int, ...]:
    """Greedy top-``k`` by score under a token budget, returned in chronological order.

    Pages are visited in descending score order; a page that would overflow the
    budget is skipped and later (smaller) pages may still fit.
    """
    order = torch.argsort(scores.detach().float().cpu(), descending=True, stable=True).tolist()
    chosen: list[int] = []
    used = 0
    for index in order:
        if len(chosen) == top_k:
            break
        tokens = num_tokens[index]
        if token_budget is None or used + tokens <= token_budget:
            chosen.append(index)
            used += tokens
    return tuple(sorted(page_ids[i] for i in chosen))


class CandidateSource(Protocol):
    """What a retrieval session needs from a memory."""

    @property
    def version(self) -> int: ...

    @property
    def num_kv_heads(self) -> int: ...

    @property
    def device(self) -> torch.device: ...

    def candidate_page_ids(self, include_window: bool) -> tuple[int, ...]: ...

    def page_tokens(self, page_id: int) -> int: ...

    def candidate_banks(
        self, layer: int, *, with_patches: bool, include_window: bool
    ) -> list[CandidateBank]: ...


@dataclass(frozen=True)
class RetrievalResult:
    """Pages selected for one layer.

    ``scores`` aligns with ``candidate_page_ids`` (``None`` when every
    candidate fits the budget and scoring was skipped).
    """

    layer: int
    page_ids: tuple[int, ...]
    candidate_page_ids: tuple[int, ...]
    scores: Tensor | None


class RetrievalSession:
    """Retrieval for one question across the layers of one forward pass.

    Layers are expected in increasing order; the deep-layer EMA mixes a layer's
    scores with those of the immediately preceding layer. The candidate set is
    frozen at construction and the memory must not change while it is used.
    """

    def __init__(self, source: CandidateSource, config: RetrievalConfig) -> None:
        self._source = source
        self.config = config
        self._version = source.version
        self.candidate_page_ids = source.candidate_page_ids(config.include_window)
        self._tokens = [source.page_tokens(p) for p in self.candidate_page_ids]
        self._previous: tuple[int, Tensor] | None = None

    def _check_fresh(self) -> None:
        if self._source.version != self._version:
            raise RuntimeError("memory changed during a retrieval session; start a new session")

    @torch.inference_mode()
    def score(self, layer: int, queries: Tensor) -> Tensor:
        """Smoothed frame scores ``(N,)`` aligned with :attr:`candidate_page_ids`."""
        self._check_fresh()
        config = self.config
        calibrated = config.mode is RetrievalMode.CALIBRATED
        banks = self._source.candidate_banks(
            layer, with_patches=calibrated, include_window=config.include_window
        )
        grouped = group_queries(queries.to(self._source.device), self._source.num_kv_heads)
        if calibrated:
            potentials = torch.cat(
                [
                    calibrated_potentials(
                        grouped,
                        bank,
                        value_weighting=config.value_weighting,
                        rms_calibration=config.rms_calibration,
                        max_chunk_elements=config.max_chunk_elements,
                    )
                    for bank in banks
                ]
            )
            scores = potentials.softmax(dim=0).mean(dim=(1, 2, 3))
        else:
            scores = torch.cat([mean_key_scores(grouped, bank) for bank in banks])
        page_ids = torch.cat([bank.page_ids for bank in banks])
        if page_ids.shape[0] != len(self.candidate_page_ids):
            raise RuntimeError("candidate banks do not cover the session's candidate pages")
        scores = scores[torch.argsort(page_ids)]

        start, alpha = config.smoothing_start_layer, config.smoothing_alpha
        previous = self._previous
        if start is not None and layer >= start and previous is not None and previous[0] == layer - 1:
            scores = alpha * scores + (1.0 - alpha) * previous[1]
        self._previous = (layer, scores)
        return scores

    @torch.inference_mode()
    def retrieve(self, layer: int, queries: Tensor) -> RetrievalResult:
        """Select pages for ``layer`` given its pre-RoPE question queries ``(num_q_heads, n, d)``."""
        self._check_fresh()
        config = self.config
        candidates = self.candidate_page_ids
        budget = config.token_budget
        if len(candidates) <= config.top_k and (budget is None or sum(self._tokens) <= budget):
            return RetrievalResult(layer, candidates, candidates, None)
        scores = self.score(layer, queries)
        selected = select_pages(candidates, scores, self._tokens, config.top_k, budget)
        return RetrievalResult(layer, selected, candidates, scores)
