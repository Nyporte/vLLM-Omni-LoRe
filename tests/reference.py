"""Literal per-page reference implementations used to validate the vectorized engine.

These transcribe the research scorer (``lore_qwen._mass``, E1C/U path) and the
ReKV mean-key score one page at a time, reading pages back through the public
memory API. They are intentionally slow and loop-based.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from lore_omni import LoReArchive, SegmentLayout, StreamingKVMemory


def _grouped(memory: StreamingKVMemory, queries: Tensor) -> Tensor:
    q = queries.float().to(memory.device)
    heads = memory.geometry.num_kv_heads
    return q.reshape(heads, q.shape[0] // heads, q.shape[1], q.shape[2])


def reference_potentials(
    memory: StreamingKVMemory,
    layer: int,
    queries: Tensor,
    page_ids: tuple[int, ...],
    *,
    value_weighting: bool = True,
    rms_calibration: bool = True,
) -> Tensor:
    """``u_t`` of Eq. (8) per page, ``(N, H, G, n)``, one page at a time."""
    qq = _grouped(memory, queries)
    archive = memory.archive
    out = []
    for page_id in page_ids:
        block = memory.read_pages(layer, [page_id])
        key, value = block.keys.float(), block.values.float()
        dim, tokens = key.shape[-1], key.shape[-2]
        logits = torch.einsum("hgnd,htd->hgnt", qq, key) / math.sqrt(dim)
        factored = (
            isinstance(archive, LoReArchive)
            and page_id in archive
            and archive.page_layout(page_id) is SegmentLayout.FACTORED
        )
        if factored:
            factors = archive.page_factors(layer, page_id)
            zk, bk, zv = factors.key_coords.float(), factors.key_basis.float(), factors.value_coords.float()
            qt = torch.einsum("hgnd,hdr->hgnr", qq, bk)
            xs = torch.einsum("hgnr,htr->hgnt", qt, zk) / math.sqrt(dim)
            env = (
                qt.norm(dim=-1)[..., None]
                * (zk - zk.mean(1, keepdim=True)).norm(dim=-1)[:, None, None, :]
                / math.sqrt(dim * zk.shape[-1])
            )
        else:
            xs, zv = logits, value
            env = (
                qq.norm(dim=-1)[..., None]
                * (key - key.mean(1, keepdim=True)).norm(dim=-1)[:, None, None, :]
                / dim
            )
        vn = zv.norm(dim=-1)
        lw = (vn / (vn.mean(-1, keepdim=True) + 1e-6)).clamp_min(1e-12).log()[:, None, None, :]
        if not value_weighting:
            lw = torch.zeros_like(lw)
        psi = (xs - xs.mean(-1, keepdim=True) + lw).logsumexp(-1) - math.log(tokens)
        if rms_calibration:
            psi = psi - ((env + lw).logsumexp(-1) - math.log(tokens))
        out.append(logits.mean(-1) + psi.clamp_min(0))
    return torch.stack(out)


def reference_calibrated_scores(
    memory: StreamingKVMemory, layer: int, queries: Tensor, page_ids: tuple[int, ...]
) -> Tensor:
    return reference_potentials(memory, layer, queries, page_ids).softmax(0).mean((1, 2, 3))


def reference_mean_key_scores(
    memory: StreamingKVMemory, layer: int, queries: Tensor, page_ids: tuple[int, ...]
) -> Tensor:
    qq = _grouped(memory, queries)
    scores = []
    for page_id in page_ids:
        key = memory.read_pages(layer, [page_id]).keys.float()
        scores.append(torch.einsum("hgd,hd->", qq.mean(2), key.mean(1)))
    return torch.stack(scores)
