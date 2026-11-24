"""Value types exchanged across the memory boundary.

* :class:`PageKV` — one incoming page (all layers), as produced by the model.
* :class:`KVBlock` — one layer's worth of attention-ready KV with positions.
* :class:`PageBatch` — internal padded batch of pages for one layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import KVGeometry

__all__ = ["KVBlock", "PageBatch", "PageKV", "positions_2d"]


def positions_2d(positions: Tensor, position_dims: int) -> Tensor:
    """Canonical ``(position_dims, P)`` view of 1-D ``(P,)`` or M-RoPE ``(3, P)`` position ids."""
    if positions.dim() == 1:
        if position_dims != 1:
            raise ValueError(
                f"expected ({position_dims}, P) position ids, got shape {tuple(positions.shape)}"
            )
        return positions.unsqueeze(0)
    if positions.dim() != 2 or positions.shape[0] != position_dims:
        raise ValueError(f"expected ({position_dims}, P) position ids, got shape {tuple(positions.shape)}")
    return positions


def _external_positions(positions: Tensor, position_dims: int) -> Tensor:
    return positions[0] if position_dims == 1 else positions


@dataclass(frozen=True)
class PageKV:
    """Pre-RoPE KV of one streamed page across all layers.

    Attributes:
        keys: ``(num_layers, num_kv_heads, P, head_dim)`` pre-RoPE keys.
        values: ``(num_layers, num_kv_heads, P, head_dim)`` values.
        positions: ``(P,)`` RoPE or ``(3, P)`` M-RoPE position ids.
    """

    keys: Tensor
    values: Tensor
    positions: Tensor

    @property
    def num_tokens(self) -> int:
        return int(self.keys.shape[-2])

    def validated(self, geometry: KVGeometry, device: torch.device) -> PageKV:
        """Check shapes against ``geometry`` and move to ``device`` / the KV dtype."""
        expected = (geometry.num_layers, geometry.num_kv_heads)
        for name, tensor in (("keys", self.keys), ("values", self.values)):
            if (
                tensor.dim() != 4
                or tuple(tensor.shape[:2]) != expected
                or tensor.shape[-1] != geometry.head_dim
            ):
                raise ValueError(
                    f"{name} must be (L={expected[0]}, H={expected[1]}, P, d={geometry.head_dim}), "
                    f"got {tuple(tensor.shape)}"
                )
        if self.keys.shape != self.values.shape:
            raise ValueError("keys and values must have identical shapes")
        tokens = self.num_tokens
        if not 1 <= tokens <= geometry.max_page_tokens:
            raise ValueError(f"page has {tokens} tokens; expected 1..{geometry.max_page_tokens}")
        positions = positions_2d(self.positions, geometry.position_dims)
        if positions.shape[-1] != tokens:
            raise ValueError(f"positions cover {positions.shape[-1]} tokens, page has {tokens}")
        return PageKV(
            keys=self.keys.to(device=device, dtype=geometry.dtype),
            values=self.values.to(device=device, dtype=geometry.dtype),
            positions=positions.to(device=device, dtype=torch.int64),
        )


@dataclass(frozen=True)
class KVBlock:
    """Attention-ready KV for one layer, in chronological token order.

    Attributes:
        keys: ``(num_kv_heads, T, head_dim)`` pre-RoPE keys.
        values: ``(num_kv_heads, T, head_dim)`` values.
        positions: ``(T,)`` or ``(3, T)`` position ids for re-applying RoPE.
        page_ids: pages contributing tokens, in order (the sink has no page id).
        page_tokens: token count of each entry of ``page_ids``.
    """

    keys: Tensor
    values: Tensor
    positions: Tensor
    page_ids: tuple[int, ...] = ()
    page_tokens: tuple[int, ...] = ()

    @property
    def num_tokens(self) -> int:
        return int(self.keys.shape[-2])

    @staticmethod
    def concat(blocks: Sequence[KVBlock]) -> KVBlock:
        if not blocks:
            raise ValueError("cannot concatenate zero blocks")
        return KVBlock(
            keys=torch.cat([b.keys for b in blocks], dim=-2),
            values=torch.cat([b.values for b in blocks], dim=-2),
            positions=torch.cat([b.positions for b in blocks], dim=-1),
            page_ids=sum((b.page_ids for b in blocks), ()),
            page_tokens=sum((b.page_tokens for b in blocks), ()),
        )


@dataclass(frozen=True)
class PageBatch:
    """Pages of one layer padded to a common token length.

    ``keys``/``values`` are ``(n, H, P_max, d)``; ``positions`` is ``(n, position_dims, P_max)``.
    Only the first ``num_tokens[i]`` tokens of page ``i`` are meaningful.
    """

    page_ids: tuple[int, ...]
    num_tokens: tuple[int, ...]
    keys: Tensor
    values: Tensor
    positions: Tensor

    def __len__(self) -> int:
        return len(self.page_ids)

    @staticmethod
    def concat(batches: Sequence[PageBatch]) -> PageBatch:
        batches = [b for b in batches if len(b)]
        if len(batches) == 1:
            return batches[0]
        if not batches:
            raise ValueError("cannot concatenate zero non-empty batches")
        return PageBatch(
            page_ids=sum((b.page_ids for b in batches), ()),
            num_tokens=sum((b.num_tokens for b in batches), ()),
            keys=torch.cat([b.keys for b in batches]),
            values=torch.cat([b.values for b in batches]),
            positions=torch.cat([b.positions for b in batches]),
        )

    def chronological(self) -> PageBatch:
        order = sorted(range(len(self)), key=self.page_ids.__getitem__)
        if order == list(range(len(self))):
            return self
        index = torch.tensor(order, device=self.keys.device)
        return PageBatch(
            page_ids=tuple(self.page_ids[i] for i in order),
            num_tokens=tuple(self.num_tokens[i] for i in order),
            keys=self.keys.index_select(0, index),
            values=self.values.index_select(0, index),
            positions=self.positions.index_select(0, index),
        )

    def to_block(self, position_dims: int) -> KVBlock:
        """Flatten the valid tokens into one ``(H, T, d)`` block."""
        n, heads, max_tokens, dim = self.keys.shape
        keys = self.keys.transpose(0, 1)  # (H, n, P_max, d)
        values = self.values.transpose(0, 1)
        positions = self.positions.transpose(0, 1)  # (position_dims, n, P_max)
        if all(t == max_tokens for t in self.num_tokens):
            keys = keys.reshape(heads, n * max_tokens, dim)
            values = values.reshape(heads, n * max_tokens, dim)
            positions = positions.reshape(position_dims, n * max_tokens)
        else:
            counts = torch.tensor(self.num_tokens, device=self.keys.device)
            mask = torch.arange(max_tokens, device=self.keys.device) < counts[:, None]
            keys, values, positions = keys[:, mask], values[:, mask], positions[:, mask]
        return KVBlock(
            keys=keys,
            values=values,
            positions=_external_positions(positions, position_dims),
            page_ids=self.page_ids,
            page_tokens=self.num_tokens,
        )
