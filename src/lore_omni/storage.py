"""Append-only columnar storage for archived pages.

A :class:`PageArena` stores one *row* per archived page (or per segment, for
bases) in fixed-size blocks. Within a block, per-layer columns are laid out
layer-major — ``(L, block_rows, *shape)`` — so the slice a retrieval layer
needs is contiguous and moves to the GPU with one copy per block. Blocks are
never reallocated, so growth costs no copies and the reserved slack is bounded
by one block per column.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .ledger import MemoryCategory, StorageRecord

__all__ = ["Column", "PageArena", "pad_axis"]


def pad_axis(x: Tensor, size: int, dim: int, value: float = 0.0) -> Tensor:
    """Right-pad ``x`` along ``dim`` to ``size`` with ``value``."""
    missing = size - x.shape[dim]
    if missing < 0:
        raise ValueError(f"cannot pad axis of length {x.shape[dim]} down to {size}")
    if missing == 0:
        return x
    shape = list(x.shape)
    shape[dim] = missing
    return torch.cat([x, x.new_full(shape, value)], dim=dim)


@dataclass(frozen=True)
class Column:
    """Schema of one arena column (shape excludes the layer and row axes)."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    category: MemoryCategory
    per_layer: bool = True


class PageArena:
    """Fixed-schema, append-only, block-allocated row store."""

    def __init__(
        self,
        columns: Mapping[str, Column],
        *,
        num_layers: int,
        block_rows: int,
        device: torch.device,
        pin_memory: bool = False,
    ) -> None:
        self.columns = dict(columns)
        self.num_layers = num_layers
        self.block_rows = block_rows
        self.device = device
        self.pin_memory = pin_memory and device.type == "cpu" and torch.cuda.is_available()
        self._blocks: dict[str, list[Tensor]] = {name: [] for name in self.columns}
        self._rows = 0

    def __len__(self) -> int:
        return self._rows

    @property
    def capacity(self) -> int:
        return len(next(iter(self._blocks.values()))) * self.block_rows

    def _block_shape(self, column: Column) -> tuple[int, ...]:
        if column.per_layer:
            return (self.num_layers, self.block_rows, *column.shape)
        return (self.block_rows, *column.shape)

    def _grow(self) -> None:
        for name, column in self.columns.items():
            block = torch.empty(
                self._block_shape(column), dtype=column.dtype, device=self.device, pin_memory=self.pin_memory
            )
            self._blocks[name].append(block)

    def append(self, row: Mapping[str, Tensor]) -> int:
        """Write one row; per-layer values are ``(L, *shape)``, others ``shape``. Returns the row index."""
        if row.keys() != self.columns.keys():
            raise KeyError(f"row columns {sorted(row)} do not match schema {sorted(self.columns)}")
        index = self._rows
        block, offset = divmod(index, self.block_rows)
        if block == len(next(iter(self._blocks.values()))):
            self._grow()
        for name, value in row.items():
            column = self.columns[name]
            target = self._blocks[name][block]
            target = target[:, offset] if column.per_layer else target[offset]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"column {name!r}: expected shape {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            target.copy_(value)
        self._rows += 1
        return index

    def _parts(self, name: str, layer: int | None) -> list[Tensor]:
        column = self.columns[name]
        if column.per_layer and layer is None:
            raise ValueError(f"column {name!r} is per-layer: a layer index is required")
        parts = [block[layer] if column.per_layer else block for block in self._blocks[name]]
        full, tail = divmod(self._rows, self.block_rows)
        parts = parts[: full + (1 if tail else 0)]
        if tail:
            parts[-1] = parts[-1][:tail]
        return parts

    def column(self, name: str, *, layer: int | None = None, device: torch.device | None = None) -> Tensor:
        """All committed rows of ``name`` (for ``layer``), as ``(rows, *shape)`` on ``device``."""
        device = device or self.device
        parts = [part.to(device, non_blocking=True) for part in self._parts(name, layer)]
        if not parts:
            column = self.columns[name]
            return torch.empty((0, *column.shape), dtype=column.dtype, device=device)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def gather(
        self,
        name: str,
        rows: Sequence[int],
        *,
        layer: int | None = None,
        device: torch.device | None = None,
    ) -> Tensor:
        """Selected rows of ``name`` (for ``layer``), in the order given."""
        device = device or self.device
        column = self.columns[name]
        parts = self._parts(name, layer)
        out = torch.empty((len(rows), *column.shape), dtype=column.dtype, device=device)
        if not rows:
            return out
        index = torch.as_tensor(rows, dtype=torch.int64)
        if int(index.min()) < 0 or int(index.max()) >= self._rows:
            raise IndexError(f"row index out of range for {self._rows} rows")
        blocks, offsets = index // self.block_rows, index % self.block_rows
        for block in blocks.unique().tolist():
            hits = (blocks == block).nonzero().squeeze(1)
            source = parts[block].index_select(0, offsets[hits].to(parts[block].device))
            out[hits.to(device)] = source.to(device, non_blocking=True)
        return out

    def row(self, name: str, index: int, *, device: torch.device | None = None) -> Tensor:
        """One full row: ``(L, *shape)`` for per-layer columns."""
        device = device or self.device
        column = self.columns[name]
        block, offset = divmod(index, self.block_rows)
        if not 0 <= index < self._rows:
            raise IndexError(f"row {index} out of range for {self._rows} rows")
        tensor = self._blocks[name][block]
        tensor = tensor[:, offset] if column.per_layer else tensor[offset]
        return tensor.to(device, non_blocking=True)

    def storage_records(self) -> Iterator[StorageRecord]:
        full, tail = divmod(self._rows, self.block_rows)
        for name, blocks in self._blocks.items():
            column = self.columns[name]
            for index, block in enumerate(blocks):
                rows = self.block_rows if index < full else (tail if index == full else 0)
                used = block.untyped_storage().nbytes() * rows // self.block_rows
                yield StorageRecord(column.category, block, used)
