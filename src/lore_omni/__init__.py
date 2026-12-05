"""LoRe: low-rank KV cache compression and retrieval in shot-shared subspaces.

Stage 1 core: a framework-agnostic, GPU-accelerated streaming KV memory.

Typical use::

    from lore_omni import KVGeometry, MemoryConfig, PageKV, StreamingKVMemory

    memory = StreamingKVMemory(KVGeometry(num_layers=36, num_kv_heads=8, head_dim=128, max_page_tokens=94))
    for keys, values, positions in stream:          # pre-RoPE (L, H, P, d) per page
        memory.append(PageKV(keys, values, positions))

    session = memory.retrieval()                    # one per question
    for layer, queries in enumerate(question_queries):  # pre-RoPE (num_q_heads, n, d)
        selected = session.retrieve(layer, queries).page_ids
        context = memory.attention_context(layer, selected)
"""

from .archive import Archive, ExactArchive, LoReArchive, NullArchive, PageFactors, SegmentInfo, SegmentState
from .codec import SegmentLayout
from .config import (
    CodecConfig,
    KVGeometry,
    MemoryConfig,
    MemoryPolicy,
    RetrievalConfig,
    RetrievalMode,
    SegmentationConfig,
)
from .ledger import MemoryCategory, MemoryLedger
from .linalg import SpectralSolver
from .memory import StreamingKVMemory
from .pages import KVBlock, PageKV
from .retrieval import RetrievalResult, RetrievalSession
from .segmentation import CutReason, SegmentationEvent, SpectralSegmenter

__version__ = "0.1.0"


def __getattr__(name: str):
    # The WebSocket client needs only ``websockets``; it is imported on first use.
    if name in ("LoReWebSocketClient", "LoReStreamError"):
        from . import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Archive",
    "CodecConfig",
    "CutReason",
    "ExactArchive",
    "KVBlock",
    "KVGeometry",
    "LoReArchive",
    "LoReStreamError",
    "LoReWebSocketClient",
    "MemoryCategory",
    "MemoryConfig",
    "MemoryLedger",
    "MemoryPolicy",
    "NullArchive",
    "PageFactors",
    "PageKV",
    "RetrievalConfig",
    "RetrievalMode",
    "RetrievalResult",
    "RetrievalSession",
    "SegmentInfo",
    "SegmentLayout",
    "SegmentState",
    "SegmentationConfig",
    "SegmentationEvent",
    "SpectralSegmenter",
    "SpectralSolver",
    "StreamingKVMemory",
    "__version__",
]
