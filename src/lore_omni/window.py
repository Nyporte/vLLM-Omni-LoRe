"""Exact GPU-resident KV: the attention sink and the bounded sliding window.

The window is a fixed pool of page *slots* allocated once at construction —
the same idea as a paged KV block table. Pages resident in the window are only
ever exposed as views of their slot; when a page is evicted its slot is
recycled in place. Because the pool is never reallocated, no view can pin a
retired GPU buffer and window memory is bounded by construction.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import KVGeometry
from .ledger import MemoryCategory, StorageRecord
from .pages import KVBlock, PageBatch, PageKV, positions_2d

__all__ = ["SinkStore", "SlidingWindow"]


@dataclass(frozen=True)
class _Resident:
    page_id: int
    slot: int
    num_tokens: int


class SlidingWindow:
    """FIFO window of at most ``capacity`` exact pages in a preallocated slot pool."""

    def __init__(self, geometry: KVGeometry, capacity: int, device: torch.device) -> None:
        if capacity < 1:
            raise ValueError("window capacity must be at least one page")
        self.geometry = geometry
        self.capacity = capacity
        shape = (
            geometry.num_layers,
            capacity,
            geometry.num_kv_heads,
            geometry.max_page_tokens,
            geometry.head_dim,
        )
        # Zero-initialised so padded tail tokens are always finite.
        self.keys = torch.zeros(shape, dtype=geometry.dtype, device=device)
        self.values = torch.zeros(shape, dtype=geometry.dtype, device=device)
        self.positions = torch.zeros(
            (capacity, geometry.position_dims, geometry.max_page_tokens), dtype=torch.int64, device=device
        )
        self._free = list(range(capacity - 1, -1, -1))
        self._residents: deque[_Resident] = deque()
        self._by_page: dict[int, _Resident] = {}

    def __len__(self) -> int:
        return len(self._residents)

    def __contains__(self, page_id: int) -> bool:
        return page_id in self._by_page

    @property
    def is_full(self) -> bool:
        return len(self._residents) == self.capacity

    @property
    def page_ids(self) -> tuple[int, ...]:
        """Resident pages, oldest first."""
        return tuple(r.page_id for r in self._residents)

    def oldest(self) -> int | None:
        return self._residents[0].page_id if self._residents else None

    def num_tokens(self, page_id: int) -> int:
        return self._by_page[page_id].num_tokens

    def insert(self, page_id: int, page: PageKV) -> None:
        """Copy ``page`` into a free slot (the window's single owned copy)."""
        if not self._free:
            raise RuntimeError("sliding window is full; evict before inserting")
        slot = self._free.pop()
        tokens = page.num_tokens
        self.keys[:, slot, :, :tokens].copy_(page.keys)
        self.values[:, slot, :, :tokens].copy_(page.values)
        self.positions[slot, :, :tokens].copy_(positions_2d(page.positions, self.geometry.position_dims))
        resident = _Resident(page_id, slot, tokens)
        self._residents.append(resident)
        self._by_page[page_id] = resident

    def view(self, page_id: int) -> PageKV:
        """Borrowed exact view ``(L, H, P, d)`` of a resident page; valid until its eviction."""
        resident = self._by_page[page_id]
        slot, tokens = resident.slot, resident.num_tokens
        return PageKV(
            keys=self.keys[:, slot, :, :tokens],
            values=self.values[:, slot, :, :tokens],
            positions=self.positions[slot, :, :tokens],
        )

    def release_oldest(self) -> int:
        """Drop the oldest page and recycle its slot. Returns its page id."""
        resident = self._residents.popleft()
        del self._by_page[resident.page_id]
        self._free.append(resident.slot)
        return resident.page_id

    def _slots(self, page_ids: Sequence[int]) -> tuple[Tensor, tuple[int, ...]]:
        residents = [self._by_page[p] for p in page_ids]
        slots = torch.tensor([r.slot for r in residents], dtype=torch.int64, device=self.keys.device)
        return slots, tuple(r.num_tokens for r in residents)

    def batch(self, layer: int, page_ids: Sequence[int] | None = None) -> PageBatch:
        """Padded exact pages of one layer (default: all residents, oldest first)."""
        page_ids = self.page_ids if page_ids is None else tuple(page_ids)
        slots, tokens = self._slots(page_ids)
        return PageBatch(
            page_ids=page_ids,
            num_tokens=tokens,
            keys=self.keys[layer].index_select(0, slots),
            values=self.values[layer].index_select(0, slots),
            positions=self.positions.index_select(0, slots),
        )

    def storage_records(self) -> Iterator[StorageRecord]:
        for tensor in (self.keys, self.values, self.positions):
            yield StorageRecord(MemoryCategory.WINDOW, tensor)


class SinkStore:
    """Exact, never-evicted initial tokens (system prompt / attention sink)."""

    def __init__(self, geometry: KVGeometry, device: torch.device) -> None:
        self.geometry = geometry
        self.device = device
        self.keys: Tensor | None = None
        self.values: Tensor | None = None
        self.positions: Tensor | None = None

    @property
    def num_tokens(self) -> int:
        return 0 if self.keys is None else int(self.keys.shape[-2])

    def set(self, keys: Tensor, values: Tensor, positions: Tensor) -> None:
        """Own a contiguous copy of ``(L, H, S, d)`` sink keys/values and their positions."""
        geometry = self.geometry
        expected = (geometry.num_layers, geometry.num_kv_heads)
        if keys.dim() != 4 or tuple(keys.shape[:2]) != expected or keys.shape[-1] != geometry.head_dim:
            raise ValueError(f"sink keys must be (L, H, S, d), got {tuple(keys.shape)}")
        if keys.shape != values.shape:
            raise ValueError("sink keys and values must have identical shapes")
        positions = positions_2d(positions, geometry.position_dims)
        if positions.shape[-1] != keys.shape[-2]:
            raise ValueError("sink positions do not match the number of sink tokens")
        self.keys = keys.to(self.device, geometry.dtype, copy=True).contiguous()
        self.values = values.to(self.device, geometry.dtype, copy=True).contiguous()
        self.positions = positions.to(self.device, torch.int64, copy=True).contiguous()

    def block(self, layer: int) -> KVBlock | None:
        if self.keys is None or self.values is None or self.positions is None:
            return None
        positions = self.positions[0] if self.geometry.position_dims == 1 else self.positions
        return KVBlock(self.keys[layer], self.values[layer], positions)

    def storage_records(self) -> Iterator[StorageRecord]:
        for tensor in (self.keys, self.values, self.positions):
            if tensor is not None:
                yield StorageRecord(MemoryCategory.SINK, tensor)
