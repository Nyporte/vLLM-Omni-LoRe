"""Exact physical memory accounting.

Every component reports the tensors it owns as :class:`StorageRecord` s. The
ledger deduplicates them by ``(device, storage pointer)`` — a borrowed view
never counts twice — and attributes each storage's bytes to one category.
Rows reserved but not yet written in append-only arenas are reported
separately as :attr:`MemoryCategory.RESERVED`, so category bytes always sum to
the physical total.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from torch import Tensor

__all__ = ["ARCHIVE_CATEGORIES", "MemoryCategory", "MemoryLedger", "StorageRecord"]


class MemoryCategory(enum.StrEnum):
    SINK = "sink"
    """Exact attention-sink tokens (GPU)."""
    WINDOW = "window"
    """Exact bounded sliding-window slot pool (GPU)."""
    QR_STATE = "qr_state"
    """FP64 ``R_S`` statistics: the open segment's on the compute device, sealed segments awaiting
    their basis fit on the archive device."""
    BASES = "bases"
    """Shot-shared orthonormal bases ``B_S^(K)``, ``B_S^(V)``."""
    COORDINATES = "coordinates"
    """Per-page coordinates ``Z^(K)``, ``Z^(V)``."""
    RESIDUALS = "residuals"
    """Sparse key outlier residuals ``O_t`` (values and token indices)."""
    EXACT_PAGES = "exact_pages"
    """Uncompressed archived pages (``exact_archive`` and the dense fallback)."""
    RETRIEVAL_METADATA = "retrieval_metadata"
    """Precomputed frame-mean keys, value log-weights and centered coordinate norms."""
    PAGE_METADATA = "page_metadata"
    """Page ids, token counts, position ids and segment indices."""
    RESERVED = "reserved"
    """Allocated but not yet written arena rows."""


ARCHIVE_CATEGORIES = frozenset(
    {
        MemoryCategory.BASES,
        MemoryCategory.COORDINATES,
        MemoryCategory.RESIDUALS,
        MemoryCategory.EXACT_PAGES,
        MemoryCategory.RETRIEVAL_METADATA,
        MemoryCategory.PAGE_METADATA,
    }
)


@dataclass(frozen=True)
class StorageRecord:
    """A tensor owned by a component, attributed to ``category``.

    ``used_bytes`` (default: the whole storage) is the committed part; the
    remainder of the storage is accounted as :attr:`MemoryCategory.RESERVED`.
    """

    category: MemoryCategory
    tensor: Tensor
    used_bytes: int | None = None


def _storage_key(tensor: Tensor) -> tuple[str, int | None, int]:
    storage = tensor.untyped_storage()
    return (tensor.device.type, tensor.device.index, storage.data_ptr())


@dataclass(frozen=True)
class MemoryLedger:
    """Snapshot of unique physical storage held by a memory instance."""

    bytes_by_category: Mapping[MemoryCategory, int]
    gpu_bytes: int
    cpu_bytes: int
    equivalent_raw_bytes: int
    """Uncompressed K+V bytes of the archived pages (the compression baseline)."""
    archived_pages: int
    window_pages: int
    storage_count: int = 0
    """Number of distinct storages counted."""
    devices: Mapping[str, int] = field(default_factory=dict)

    @classmethod
    def from_records(
        cls,
        records: Iterable[StorageRecord],
        *,
        equivalent_raw_bytes: int,
        archived_pages: int,
        window_pages: int,
    ) -> MemoryLedger:
        by_category = {category: 0 for category in MemoryCategory}
        devices: dict[str, int] = {}
        seen: set[tuple[str, int | None, int]] = set()
        for record in records:
            storage = record.tensor.untyped_storage()
            physical = storage.nbytes()
            key = _storage_key(record.tensor)
            if physical == 0 or key in seen:
                continue
            seen.add(key)
            used = physical if record.used_bytes is None else min(record.used_bytes, physical)
            by_category[record.category] += used
            by_category[MemoryCategory.RESERVED] += physical - used
            device = str(record.tensor.device)
            devices[device] = devices.get(device, 0) + physical
        gpu = sum(size for name, size in devices.items() if name.startswith("cuda"))
        cpu = sum(size for name, size in devices.items() if name.startswith("cpu"))
        return cls(
            bytes_by_category=by_category,
            gpu_bytes=gpu,
            cpu_bytes=cpu,
            equivalent_raw_bytes=equivalent_raw_bytes,
            archived_pages=archived_pages,
            window_pages=window_pages,
            storage_count=len(seen),
            devices=devices,
        )

    def __getitem__(self, category: MemoryCategory) -> int:
        return self.bytes_by_category[category]

    @property
    def total_bytes(self) -> int:
        return self.gpu_bytes + self.cpu_bytes

    @property
    def archive_bytes(self) -> int:
        """Committed persistent archive bytes (excludes QR state and reserved rows)."""
        return sum(self.bytes_by_category[c] for c in ARCHIVE_CATEGORIES)

    @property
    def window_and_sink_bytes(self) -> int:
        return self.bytes_by_category[MemoryCategory.WINDOW] + self.bytes_by_category[MemoryCategory.SINK]

    @property
    def compression_ratio(self) -> float | None:
        """``equivalent_raw_bytes / archive_bytes`` (``None`` while nothing is archived)."""
        if self.archive_bytes == 0:
            return None
        return self.equivalent_raw_bytes / self.archive_bytes

    def as_dict(self) -> dict[str, float | int | None]:
        summary: dict[str, float | int | None] = {
            f"{c.value}_bytes": b for c, b in self.bytes_by_category.items()
        }
        summary.update(
            gpu_bytes=self.gpu_bytes,
            cpu_bytes=self.cpu_bytes,
            total_bytes=self.total_bytes,
            archive_bytes=self.archive_bytes,
            equivalent_raw_bytes=self.equivalent_raw_bytes,
            compression_ratio=self.compression_ratio,
            archived_pages=self.archived_pages,
            window_pages=self.window_pages,
        )
        return summary
