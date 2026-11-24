"""The streaming KV memory of one session: sink + bounded GPU window + archive.

:class:`StreamingKVMemory` is the single entry point a serving runtime talks to:

* :meth:`~StreamingKVMemory.append` ingests one page (pre-RoPE K/V for all
  layers plus position ids). The archive observes it first (segmentation under
  ``lore``), then the oldest window page — if the window is full — is handed to
  the archive and its slot recycled, and finally the new page is copied into
  the window.
* :meth:`~StreamingKVMemory.retrieval` opens a per-question
  :class:`~lore_omni.retrieval.RetrievalSession` that selects archived pages
  layer by layer.
* :meth:`~StreamingKVMemory.attention_context` assembles, for one layer, the
  sink, the retrieved pages (exact or reconstructed) and the window, in
  chronological order with their position ids.
* :meth:`~StreamingKVMemory.ledger` reports exact physical memory.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator

import torch

from .archive import Archive, create_archive
from .config import KVGeometry, MemoryConfig, MemoryPolicy, RetrievalConfig
from .ledger import MemoryLedger, StorageRecord
from .pages import KVBlock, PageBatch, PageKV
from .retrieval import CandidateBank, RetrievalSession
from .segmentation import SegmentationEvent
from .window import SinkStore, SlidingWindow

__all__ = ["StreamingKVMemory"]


class StreamingKVMemory:
    """Two-tier streaming KV memory with a pluggable archive policy."""

    def __init__(self, geometry: KVGeometry, config: MemoryConfig | None = None) -> None:
        config = config or MemoryConfig()
        config.validate_for(geometry)
        device = torch.device(config.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("StreamingKVMemory was configured for CUDA but no GPU is available")
        self.geometry = geometry
        self.config = config
        self._device = device
        self._sink = SinkStore(geometry, device)
        self._window = SlidingWindow(geometry, config.window_pages, device)
        self._archive: Archive = create_archive(geometry, config)
        self._next_page_id = 0
        self._version = 0

    # ------------------------------------------------------------------ properties
    @property
    def policy(self) -> MemoryPolicy:
        return self.config.policy

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def num_kv_heads(self) -> int:
        return self.geometry.num_kv_heads

    @property
    def version(self) -> int:
        """Incremented on every mutation; retrieval sessions use it to detect staleness."""
        return self._version

    @property
    def archive(self) -> Archive:
        return self._archive

    @property
    def num_pages(self) -> int:
        """Pages ingested so far (page ids are ``0 .. num_pages - 1``)."""
        return self._next_page_id

    @property
    def window_page_ids(self) -> tuple[int, ...]:
        return self._window.page_ids

    @property
    def archived_page_ids(self) -> tuple[int, ...]:
        return self._archive.page_ids

    @property
    def segmentation_trace(self) -> tuple[SegmentationEvent, ...]:
        return self._archive.trace

    def page_tokens(self, page_id: int) -> int:
        if page_id in self._window:
            return self._window.num_tokens(page_id)
        if page_id in self._archive:
            return self._archive.num_tokens(page_id)
        raise KeyError(f"page {page_id} is not resident (never ingested, or dropped)")

    # ------------------------------------------------------------------ ingestion
    @torch.inference_mode()
    def set_sink(self, keys: torch.Tensor, values: torch.Tensor, positions: torch.Tensor) -> None:
        """Install the exact, never-evicted sink tokens ``(L, H, S, d)`` (e.g. the system prompt)."""
        self._sink.set(keys, values, positions)
        self._version += 1

    @torch.inference_mode()
    def append(self, page: PageKV) -> int:
        """Ingest one page and return its page id."""
        page = page.validated(self.geometry, self._device)
        page_id = self._next_page_id
        victim = self._window.oldest() if self._window.is_full else None
        # The archive sees the new page before the eviction, so a segment can be
        # sealed before any of its pages leaves the window.
        self._archive.admit(page_id, page, evicting=victim)
        if victim is not None:
            self._archive.evict(victim, self._window.view(victim))
            self._window.release_oldest()
        self._window.insert(page_id, page)
        self._next_page_id += 1
        self._version += 1
        return page_id

    # ------------------------------------------------------------------ retrieval
    def retrieval(self, config: RetrievalConfig | None = None) -> RetrievalSession:
        """Open a retrieval session for one question (default: the policy's scorer)."""
        return RetrievalSession(self, config or self.config.default_retrieval())

    def candidate_page_ids(self, include_window: bool) -> tuple[int, ...]:
        window = self._window.page_ids if include_window else ()
        return self._archive.page_ids + window

    def candidate_banks(self, layer: int, *, with_patches: bool, include_window: bool) -> list[CandidateBank]:
        banks = self._archive.candidate_banks(layer, with_patches=with_patches)
        if include_window and len(self._window):
            banks.append(CandidateBank.from_exact_pages(self._window.batch(layer), with_patches=with_patches))
        return banks

    # ------------------------------------------------------------------ reads
    def _empty_block(self) -> KVBlock:
        geometry = self.geometry
        empty = torch.empty(
            (geometry.num_kv_heads, 0, geometry.head_dim), dtype=geometry.dtype, device=self._device
        )
        positions = torch.empty((geometry.position_dims, 0), dtype=torch.int64, device=self._device)
        return KVBlock(empty, empty.clone(), positions[0] if geometry.position_dims == 1 else positions)

    @torch.inference_mode()
    def read_pages(self, layer: int, page_ids: Iterable[int]) -> KVBlock:
        """KV of the given pages for ``layer`` in chronological order.

        Window pages are read exactly; archived pages are reconstructed (or read
        exactly when stored dense).
        """
        ids = sorted(set(page_ids))
        in_window = [p for p in ids if p in self._window]
        archived = [p for p in ids if p in self._archive]
        missing = sorted(set(ids) - set(in_window) - set(archived))
        if missing:
            raise KeyError(f"pages {missing} are not resident (never ingested, or dropped)")
        batches: list[PageBatch] = []
        if archived:
            batches.append(self._archive.read(layer, archived))
        if in_window:
            batches.append(self._window.batch(layer, in_window))
        if not batches:
            return self._empty_block()
        return PageBatch.concat(batches).chronological().to_block(self.geometry.position_dims)

    @torch.inference_mode()
    def attention_context(self, layer: int, retrieved: Iterable[int] = ()) -> KVBlock:
        """``[sink, retrieved pages, window]`` for ``layer`` (Eq. 2), chronological, pre-RoPE."""
        blocks = []
        sink = self._sink.block(layer)
        if sink is not None:
            blocks.append(sink)
        blocks.append(self.read_pages(layer, set(retrieved) | set(self._window.page_ids)))
        return KVBlock.concat(blocks)

    # ------------------------------------------------------------------ accounting
    def storage_records(self) -> Iterator[StorageRecord]:
        """Every tensor this memory owns, attributed to a :class:`MemoryCategory`."""
        return itertools.chain(
            self._sink.storage_records(), self._window.storage_records(), self._archive.storage_records()
        )

    def ledger(self) -> MemoryLedger:
        """Exact physical memory snapshot (see :class:`~lore_omni.ledger.MemoryLedger`)."""
        return MemoryLedger.from_records(
            self.storage_records(),
            equivalent_raw_bytes=self._archive.equivalent_raw_bytes,
            archived_pages=len(self._archive),
            window_pages=len(self._window),
        )

    def stats(self) -> dict[str, object]:
        return {
            "pages_ingested": self._next_page_id,
            "window_pages": len(self._window),
            "sink_tokens": self._sink.num_tokens,
            **self._archive.stats(),
        }
