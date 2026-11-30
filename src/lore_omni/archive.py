"""Archives: what happens to pages after they leave the GPU sliding window.

Three policies share one interface so system benchmarks can swap them freely:

* :class:`LoReArchive` — shot-shared low-rank archive with error-bounded
  segmentation (the paper's method).
* :class:`ExactArchive` — uncompressed offload archive (ReKV).
* :class:`NullArchive` — no archive; evicted pages are dropped.

Lifecycle under ``lore`` (deferred eviction encoding)::

    admit(t)  --> page t joins the OPEN segment (borrowed window slot, zero archive bytes)
                  or the open segment is SEALED (keeps only its FP64 R_S, parked on the
                  archive device) and t opens a new one
    evict(p)  --> first eviction of a sealed segment fits B_S from R_S and releases R_S;
                  page p is projected straight from its window view into the archive

The memory calls :meth:`Archive.admit` *before* evicting, passing the page it
is about to evict, so a segment is always sealed before any of its pages
leaves the window.
"""

from __future__ import annotations

import enum
import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import ClassVar

import torch

from .codec import (
    SegmentLayout,
    SharedBasis,
    choose_layout,
    encode_page,
    fit_shared_basis,
    page_statistics,
    reconstruct_keys,
    reconstruct_values,
)
from .config import KVGeometry, MemoryConfig, MemoryPolicy
from .ledger import MemoryCategory, StorageRecord
from .linalg import SpectralSolver
from .pages import PageBatch, PageKV
from .retrieval import CandidateBank
from .segmentation import Admission, CutReason, SegmentationEvent, SegmentSpectrum, SpectralSegmenter
from .storage import Column, PageArena, pad_axis

__all__ = [
    "Archive",
    "ExactArchive",
    "LoReArchive",
    "NullArchive",
    "PageFactors",
    "SegmentInfo",
    "SegmentState",
    "create_archive",
]

logger = logging.getLogger(__name__)

_METADATA = MemoryCategory.PAGE_METADATA
_RETRIEVAL = MemoryCategory.RETRIEVAL_METADATA


def _scalar(value: int) -> torch.Tensor:
    return torch.tensor(value, dtype=torch.int64)


class Archive(ABC):
    """Common bookkeeping of archived pages (chronological ids, token counts, raw bytes)."""

    policy: ClassVar[MemoryPolicy]

    def __init__(self, geometry: KVGeometry, config: MemoryConfig) -> None:
        self.geometry = geometry
        self.config = config
        self.device = torch.device(config.device)
        self.archive_device = torch.device(config.archive_device)
        self._page_ids: list[int] = []
        self._tokens: dict[int, int] = {}
        self._raw_bytes = 0

    def admit(self, page_id: int, page: PageKV, *, evicting: int | None) -> SegmentationEvent | None:
        """Observe a page entering the window (before ``evicting`` leaves it)."""
        return None

    def evict(self, page_id: int, page: PageKV) -> None:
        """Archive a page leaving the window; ``page`` is a borrowed view of its slot."""
        self._store(page_id, page)
        self._page_ids.append(page_id)
        self._tokens[page_id] = page.num_tokens
        self._raw_bytes += self.geometry.raw_kv_bytes(page.num_tokens)

    @abstractmethod
    def _store(self, page_id: int, page: PageKV) -> None: ...

    @abstractmethod
    def candidate_banks(self, layer: int, *, with_patches: bool) -> list[CandidateBank]:
        """Scoring inputs of all archived pages for ``layer`` on the compute device."""

    @abstractmethod
    def read(self, layer: int, page_ids: Sequence[int]) -> PageBatch:
        """Exact or reconstructed KV of archived pages for ``layer``."""

    @abstractmethod
    def storage_records(self) -> Iterator[StorageRecord]: ...

    def __contains__(self, page_id: object) -> bool:
        return page_id in self._tokens

    def __len__(self) -> int:
        return len(self._page_ids)

    @property
    def page_ids(self) -> tuple[int, ...]:
        """Archived pages, oldest first."""
        return tuple(self._page_ids)

    def num_tokens(self, page_id: int) -> int:
        return self._tokens[page_id]

    @property
    def equivalent_raw_bytes(self) -> int:
        """Uncompressed K+V bytes of everything archived."""
        return self._raw_bytes

    @property
    def trace(self) -> tuple[SegmentationEvent, ...]:
        return ()

    def stats(self) -> dict[str, object]:
        return {"policy": self.policy.value, "archived_pages": len(self)}


class NullArchive(Archive):
    """``window_only``: evicted history is dropped."""

    policy = MemoryPolicy.WINDOW_ONLY

    def __init__(self, geometry: KVGeometry, config: MemoryConfig) -> None:
        super().__init__(geometry, config)
        self.dropped_pages = 0

    def evict(self, page_id: int, page: PageKV) -> None:
        self.dropped_pages += 1

    def _store(self, page_id: int, page: PageKV) -> None:  # pragma: no cover - never called
        raise NotImplementedError

    def candidate_banks(self, layer: int, *, with_patches: bool) -> list[CandidateBank]:
        return []

    def read(self, layer: int, page_ids: Sequence[int]) -> PageBatch:
        raise KeyError(f"window_only memory keeps no archive (requested pages {list(page_ids)})")

    def storage_records(self) -> Iterator[StorageRecord]:
        return iter(())

    def stats(self) -> dict[str, object]:
        return {**super().stats(), "dropped_pages": self.dropped_pages}


class _DensePageStore:
    """Exact archived pages plus their precomputed retrieval statistics."""

    def __init__(self, geometry: KVGeometry, config: MemoryConfig) -> None:
        heads, tokens, dim = geometry.num_kv_heads, geometry.max_page_tokens, geometry.head_dim
        stats = config.codec.statistics_dtype
        self.geometry = geometry
        self.statistics_dtype = stats
        self.arena = PageArena(
            {
                "keys": Column((heads, tokens, dim), geometry.dtype, MemoryCategory.EXACT_PAGES),
                "values": Column((heads, tokens, dim), geometry.dtype, MemoryCategory.EXACT_PAGES),
                "mean_key": Column((heads, dim), stats, _RETRIEVAL),
                "log_weight": Column((heads, tokens), stats, _RETRIEVAL),
                "centered_norm": Column((heads, tokens), stats, _RETRIEVAL),
                "page_id": Column((), torch.int64, _METADATA, per_layer=False),
                "num_tokens": Column((), torch.int64, _METADATA, per_layer=False),
                "positions": Column(
                    (geometry.position_dims, tokens), torch.int64, _METADATA, per_layer=False
                ),
            },
            num_layers=geometry.num_layers,
            block_rows=config.arena_block_pages,
            device=torch.device(config.archive_device),
            pin_memory=config.pin_memory,
        )

    def __len__(self) -> int:
        return len(self.arena)

    def append(self, page_id: int, page: PageKV) -> int:
        tokens = self.geometry.max_page_tokens
        statistics = page_statistics(page.keys, page.keys, page.values, dtype=self.statistics_dtype)
        return self.arena.append(
            {
                "keys": pad_axis(page.keys, tokens, dim=-2),
                "values": pad_axis(page.values, tokens, dim=-2),
                "mean_key": statistics.mean_key,
                "log_weight": pad_axis(statistics.log_weight, tokens, dim=-1, value=float("-inf")),
                "centered_norm": pad_axis(statistics.centered_norm, tokens, dim=-1),
                "page_id": _scalar(page_id),
                "num_tokens": _scalar(page.num_tokens),
                "positions": pad_axis(page.positions, tokens, dim=-1),
            }
        )

    def bank(self, layer: int, device: torch.device, *, with_patches: bool) -> CandidateBank:
        arena = self.arena
        page_ids = arena.column("page_id", device=device)
        num_tokens = arena.column("num_tokens", device=device)
        mean_key = arena.column("mean_key", layer=layer, device=device)
        if not with_patches:
            return CandidateBank(page_ids, num_tokens, mean_key)
        return CandidateBank(
            page_ids,
            num_tokens,
            mean_key,
            coords=arena.column("keys", layer=layer, device=device),
            coord_mean=mean_key,
            log_weight=arena.column("log_weight", layer=layer, device=device),
            centered_norm=arena.column("centered_norm", layer=layer, device=device),
        )

    def read(self, layer: int, rows: Sequence[int], device: torch.device) -> tuple[torch.Tensor, ...]:
        arena = self.arena
        return (
            arena.gather("keys", rows, layer=layer, device=device),
            arena.gather("values", rows, layer=layer, device=device),
            arena.gather("positions", rows, device=device),
        )


@dataclass(frozen=True)
class PageFactors:
    """Unpadded low-rank factors of one archived page for one layer (introspection)."""

    key_coords: torch.Tensor
    key_basis: torch.Tensor
    value_coords: torch.Tensor
    value_basis: torch.Tensor
    residual_index: torch.Tensor
    residual_values: torch.Tensor


class _FactoredPageStore:
    """Factored pages (coordinates, residuals, statistics) and their segments' shared bases."""

    def __init__(self, geometry: KVGeometry, config: MemoryConfig) -> None:
        codec = config.codec
        heads, tokens, dim = geometry.num_kv_heads, geometry.max_page_tokens, geometry.head_dim
        key_rank, value_rank = codec.key_rank, codec.value_rank
        storage = codec.storage_dtype_for(geometry)
        stats = codec.statistics_dtype
        residual = codec.residual_tokens(tokens)
        device = torch.device(config.archive_device)
        self.geometry = geometry
        self.codec = codec
        self.storage_dtype = storage
        self.pages = PageArena(
            {
                "key_coords": Column((heads, tokens, key_rank), storage, MemoryCategory.COORDINATES),
                "value_coords": Column((heads, tokens, value_rank), storage, MemoryCategory.COORDINATES),
                "residual_index": Column((heads, residual), torch.int16, MemoryCategory.RESIDUALS),
                "residual_values": Column((heads, residual, dim), storage, MemoryCategory.RESIDUALS),
                "mean_key": Column((heads, dim), stats, _RETRIEVAL),
                "coord_mean": Column((heads, key_rank), stats, _RETRIEVAL),
                "log_weight": Column((heads, tokens), stats, _RETRIEVAL),
                "centered_norm": Column((heads, tokens), stats, _RETRIEVAL),
                "page_id": Column((), torch.int64, _METADATA, per_layer=False),
                "segment_row": Column((), torch.int64, _METADATA, per_layer=False),
                "num_tokens": Column((), torch.int64, _METADATA, per_layer=False),
                "positions": Column(
                    (geometry.position_dims, tokens), torch.int64, _METADATA, per_layer=False
                ),
            },
            num_layers=geometry.num_layers,
            block_rows=config.arena_block_pages,
            device=device,
            pin_memory=config.pin_memory,
        )
        self.bases = PageArena(
            {
                "key_basis": Column((heads, dim, key_rank), storage, MemoryCategory.BASES),
                "value_basis": Column((heads, dim, value_rank), storage, MemoryCategory.BASES),
                "segment_id": Column((), torch.int64, _METADATA, per_layer=False),
            },
            num_layers=geometry.num_layers,
            block_rows=max(1, config.arena_block_pages // 4),
            device=device,
            pin_memory=config.pin_memory,
        )

    def __len__(self) -> int:
        return len(self.pages)

    def add_basis(self, segment_id: int, basis: SharedBasis) -> int:
        return self.bases.append(
            {"key_basis": basis.keys, "value_basis": basis.values, "segment_id": _scalar(segment_id)}
        )

    def basis(self, row: int, device: torch.device) -> SharedBasis:
        return SharedBasis(
            self.bases.row("key_basis", row, device=device), self.bases.row("value_basis", row, device=device)
        )

    def append(self, page_id: int, segment_row: int, page: PageKV, basis: SharedBasis) -> int:
        tokens = self.geometry.max_page_tokens
        residual = self.codec.residual_tokens(tokens)
        encoded = encode_page(
            page.keys,
            page.values,
            basis,
            self.codec.residual_tokens(page.num_tokens),
            self.storage_dtype,
            self.codec.statistics_dtype,
        )
        statistics = encoded.statistics
        return self.pages.append(
            {
                "key_coords": pad_axis(encoded.key_coords, tokens, dim=-2),
                "value_coords": pad_axis(encoded.value_coords, tokens, dim=-2),
                "residual_index": pad_axis(encoded.residual_index, residual, dim=-1),
                "residual_values": pad_axis(encoded.residual_values, residual, dim=-2),
                "mean_key": statistics.mean_key,
                "coord_mean": statistics.coord_mean,
                "log_weight": pad_axis(statistics.log_weight, tokens, dim=-1, value=float("-inf")),
                "centered_norm": pad_axis(statistics.centered_norm, tokens, dim=-1),
                "page_id": _scalar(page_id),
                "segment_row": _scalar(segment_row),
                "num_tokens": _scalar(page.num_tokens),
                "positions": pad_axis(page.positions, tokens, dim=-1),
            }
        )

    def bank(self, layer: int, device: torch.device, *, with_patches: bool) -> CandidateBank:
        pages = self.pages
        page_ids = pages.column("page_id", device=device)
        num_tokens = pages.column("num_tokens", device=device)
        mean_key = pages.column("mean_key", layer=layer, device=device)
        if not with_patches:
            return CandidateBank(page_ids, num_tokens, mean_key)
        return CandidateBank(
            page_ids,
            num_tokens,
            mean_key,
            coords=pages.column("key_coords", layer=layer, device=device),
            coord_mean=pages.column("coord_mean", layer=layer, device=device),
            log_weight=pages.column("log_weight", layer=layer, device=device),
            centered_norm=pages.column("centered_norm", layer=layer, device=device),
            bases=self.bases.column("key_basis", layer=layer, device=device),
            segment_index=pages.column("segment_row", device=device),
        )

    def read(self, layer: int, rows: Sequence[int], device: torch.device) -> tuple[torch.Tensor, ...]:
        pages, bases = self.pages, self.bases
        segment_rows = pages.gather("segment_row", rows).tolist()
        keys = reconstruct_keys(
            pages.gather("key_coords", rows, layer=layer, device=device),
            bases.gather("key_basis", segment_rows, layer=layer, device=device),
            pages.gather("residual_index", rows, layer=layer, device=device),
            pages.gather("residual_values", rows, layer=layer, device=device),
            self.geometry.dtype,
        )
        values = reconstruct_values(
            pages.gather("value_coords", rows, layer=layer, device=device),
            bases.gather("value_basis", segment_rows, layer=layer, device=device),
            self.geometry.dtype,
        )
        return keys, values, pages.gather("positions", rows, device=device)

    def factors(self, layer: int, row: int, device: torch.device) -> PageFactors:
        pages, bases = self.pages, self.bases
        tokens = int(pages.gather("num_tokens", [row]).item())
        residual = self.codec.residual_tokens(tokens)
        segment_row = int(pages.gather("segment_row", [row]).item())

        def page_field(name: str) -> torch.Tensor:
            return pages.gather(name, [row], layer=layer, device=device)[0]

        return PageFactors(
            key_coords=page_field("key_coords")[:, :tokens],
            key_basis=bases.gather("key_basis", [segment_row], layer=layer, device=device)[0],
            value_coords=page_field("value_coords")[:, :tokens],
            value_basis=bases.gather("value_basis", [segment_row], layer=layer, device=device)[0],
            residual_index=page_field("residual_index")[:, :residual],
            residual_values=page_field("residual_values")[:, :residual],
        )


class ExactArchive(Archive):
    """``exact_archive``: uncompressed pages offloaded to ``archive_device``."""

    policy = MemoryPolicy.EXACT_ARCHIVE

    def __init__(self, geometry: KVGeometry, config: MemoryConfig) -> None:
        super().__init__(geometry, config)
        self._store_dense = _DensePageStore(geometry, config)
        self._rows: dict[int, int] = {}

    def _store(self, page_id: int, page: PageKV) -> None:
        self._rows[page_id] = self._store_dense.append(page_id, page)

    def candidate_banks(self, layer: int, *, with_patches: bool) -> list[CandidateBank]:
        if not len(self._store_dense):
            return []
        return [self._store_dense.bank(layer, self.device, with_patches=with_patches)]

    def read(self, layer: int, page_ids: Sequence[int]) -> PageBatch:
        keys, values, positions = self._store_dense.read(
            layer, [self._rows[p] for p in page_ids], self.device
        )
        return PageBatch(tuple(page_ids), tuple(self._tokens[p] for p in page_ids), keys, values, positions)

    def storage_records(self) -> Iterator[StorageRecord]:
        return self._store_dense.arena.storage_records()


class SegmentState(enum.StrEnum):
    OPEN = "open"
    """Accumulating pages; all of them are resident in the window."""
    SEALED = "sealed"
    """Closed; some pages still resident in the window awaiting eviction."""
    ARCHIVED = "archived"
    """Every page has been encoded into the archive."""


@dataclass(frozen=True)
class SegmentInfo:
    segment_id: int
    page_ids: tuple[int, ...]
    state: SegmentState
    layout: SegmentLayout | None
    archived_pages: int


@dataclass(eq=False)
class _Segment:
    segment_id: int
    page_ids: list[int]
    spectrum: SegmentSpectrum | None
    """FP64 sufficient statistic; released once the basis is fitted (or at seal, if dense)."""
    layout: SegmentLayout | None = None
    basis_row: int | None = None
    archived_pages: int = 0
    sealed: bool = False

    @property
    def state(self) -> SegmentState:
        if not self.sealed:
            return SegmentState.OPEN
        return SegmentState.ARCHIVED if self.archived_pages == len(self.page_ids) else SegmentState.SEALED


class LoReArchive(Archive):
    """``lore``: shot-shared low-rank archive with error-bounded causal segmentation."""

    policy = MemoryPolicy.LORE

    def __init__(self, geometry: KVGeometry, config: MemoryConfig) -> None:
        super().__init__(geometry, config)
        codec = config.codec
        self.solver = SpectralSolver()
        self.segmenter = SpectralSegmenter(codec.key_rank, codec.value_rank, config.segmentation, self.solver)
        self._factored = _FactoredPageStore(geometry, config)
        self._dense = _DensePageStore(geometry, config)
        self._segments: list[_Segment] = []
        self._open: _Segment | None = None
        self._pending: dict[int, _Segment] = {}  # window-resident page -> its segment
        self._location: dict[int, tuple[SegmentLayout, int]] = {}  # archived page -> (layout, row)
        self._trace: list[SegmentationEvent] = []
        self.basis_fits = 0

    # ------------------------------------------------------------------ ingestion
    def admit(self, page_id: int, page: PageKV, *, evicting: int | None) -> SegmentationEvent:
        frame = self.segmenter.measure(page.keys, page.values)
        segment = self._open
        admission = None
        if segment is not None:
            assert segment.spectrum is not None  # an open segment always owns its R_S
            admission = self.segmenter.admit(segment.spectrum, frame)
        reason = self._cut_reason(segment, admission, evicting)

        if reason is CutReason.ACCEPT:
            assert segment is not None and admission is not None
            segment.spectrum = admission.merged
            segment.page_ids.append(page_id)
        else:
            if segment is not None:
                self._seal(segment)
            segment = _Segment(len(self._segments), [page_id], SegmentSpectrum.from_frame(frame))
            self._segments.append(segment)
            self._open = segment
        self._pending[page_id] = segment
        event = SegmentationEvent(
            page_id=page_id,
            segment_id=segment.segment_id,
            cut=reason is not CutReason.ACCEPT,
            reason=reason,
            excess=None if admission is None else admission.mean_excess,
            drift=None if admission is None else admission.mean_drift,
        )
        self._trace.append(event)
        return event

    def _cut_reason(
        self, segment: _Segment | None, admission: Admission | None, evicting: int | None
    ) -> CutReason:
        """Algorithm 1, line 2: window guard first, then the error-bounded rule."""
        if segment is None or admission is None:
            return CutReason.STREAM_START
        if evicting is not None and self._pending.get(evicting) is segment:
            return CutReason.WINDOW_EVICTION_BOUNDARY
        if self.segmenter.exceeds(admission):
            return CutReason.EXCESS_DISTORTION
        return CutReason.ACCEPT

    def _seal(self, segment: _Segment) -> None:
        assert segment.spectrum is not None
        segment.sealed = True
        segment.layout = choose_layout(
            self.geometry, self.config.codec, len(segment.page_ids), segment.spectrum.num_tokens
        )
        if segment.layout is SegmentLayout.DENSE:
            segment.spectrum = None  # no basis will ever be fitted
        else:
            # Only the open segment's R_S is updated on the compute device. A sealed one just
            # waits for its basis fit, so it waits on the archive device: GPU QR state stays
            # bounded by one segment however many short segments the window holds.
            segment.spectrum = segment.spectrum.to(self.archive_device)
        if self._open is segment:
            self._open = None
        logger.debug(
            "sealed segment %d: %d pages, layout=%s",
            segment.segment_id,
            len(segment.page_ids),
            segment.layout.value,
        )

    # ------------------------------------------------------------------ eviction
    def _basis_for(self, segment: _Segment) -> SharedBasis:
        """The segment's bases on the compute device, fitted lazily at its first eviction."""
        if segment.basis_row is not None:
            return self._factored.basis(segment.basis_row, self.device)
        assert segment.spectrum is not None
        basis = fit_shared_basis(
            segment.spectrum.factor.to(self.device),
            self.config.codec,
            self.solver,
            self._factored.storage_dtype,
        )
        segment.basis_row = self._factored.add_basis(segment.segment_id, basis)
        segment.spectrum = None  # release the FP64 R_S as soon as B_S exists
        self.basis_fits += 1
        logger.debug("fitted shared basis of segment %d", segment.segment_id)
        return basis

    def _store(self, page_id: int, page: PageKV) -> None:
        segment = self._pending.pop(page_id)
        if not segment.sealed:
            raise RuntimeError(
                f"page {page_id} of the open segment {segment.segment_id} was evicted unsealed"
            )
        layout = segment.layout
        assert layout is not None  # decided at seal time
        if layout is SegmentLayout.FACTORED:
            basis = self._basis_for(segment)
            assert segment.basis_row is not None
            row = self._factored.append(page_id, segment.basis_row, page, basis)
        else:
            row = self._dense.append(page_id, page)
        self._location[page_id] = (layout, row)
        segment.archived_pages += 1

    # ------------------------------------------------------------------ reads
    def candidate_banks(self, layer: int, *, with_patches: bool) -> list[CandidateBank]:
        stores = (self._factored, self._dense)
        return [s.bank(layer, self.device, with_patches=with_patches) for s in stores if len(s)]

    def read(self, layer: int, page_ids: Sequence[int]) -> PageBatch:
        batches = []
        for layout, store in ((SegmentLayout.FACTORED, self._factored), (SegmentLayout.DENSE, self._dense)):
            ids = [p for p in page_ids if self._location[p][0] is layout]
            if ids:
                keys, values, positions = store.read(layer, [self._location[p][1] for p in ids], self.device)
                batches.append(
                    PageBatch(tuple(ids), tuple(self._tokens[p] for p in ids), keys, values, positions)
                )
        return PageBatch.concat(batches)

    def page_layout(self, page_id: int) -> SegmentLayout:
        return self._location[page_id][0]

    def page_factors(self, layer: int, page_id: int) -> PageFactors:
        """Low-rank factors of a factored archived page (for inspection and tests)."""
        layout, row = self._location[page_id]
        if layout is not SegmentLayout.FACTORED:
            raise ValueError(f"page {page_id} is stored dense")
        return self._factored.factors(layer, row, self.device)

    # ------------------------------------------------------------------ introspection
    @property
    def trace(self) -> tuple[SegmentationEvent, ...]:
        return tuple(self._trace)

    def segments(self) -> list[SegmentInfo]:
        return [
            SegmentInfo(s.segment_id, tuple(s.page_ids), s.state, s.layout, s.archived_pages)
            for s in self._segments
        ]

    def storage_records(self) -> Iterator[StorageRecord]:
        for segment in self._segments:
            if segment.spectrum is not None:
                for tensor in segment.spectrum.tensors():
                    yield StorageRecord(MemoryCategory.QR_STATE, tensor)
        yield from self._factored.pages.storage_records()
        yield from self._factored.bases.storage_records()
        yield from self._dense.arena.storage_records()

    def stats(self) -> dict[str, object]:
        states = [s.state for s in self._segments]
        layouts = [s.layout for s in self._segments if s.layout is not None]
        return {
            **super().stats(),
            "factored_pages": len(self._factored),
            "dense_pages": len(self._dense),
            "segments": len(self._segments),
            "open_segments": states.count(SegmentState.OPEN),
            "sealed_segments": states.count(SegmentState.SEALED),
            "archived_segments": states.count(SegmentState.ARCHIVED),
            "factored_segments": layouts.count(SegmentLayout.FACTORED),
            "dense_segments": layouts.count(SegmentLayout.DENSE),
            "basis_fits": self.basis_fits,
            "solver_gpu_solves": self.solver.stats.gpu_solves,
            "solver_cpu_fallbacks": self.solver.stats.cpu_fallbacks,
        }


_ARCHIVES: dict[MemoryPolicy, type[Archive]] = {
    MemoryPolicy.LORE: LoReArchive,
    MemoryPolicy.EXACT_ARCHIVE: ExactArchive,
    MemoryPolicy.WINDOW_ONLY: NullArchive,
}


def create_archive(geometry: KVGeometry, config: MemoryConfig) -> Archive:
    return _ARCHIVES[config.policy](geometry, config)
