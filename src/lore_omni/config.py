"""Static configuration of a LoRe streaming KV memory.

Every knob that changes numerical behaviour lives here, in frozen dataclasses, so
that a memory instance is fully described by ``(KVGeometry, MemoryConfig)``.
Paper symbols are given next to each field (Sec. 4 of the LoRe paper).
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field

import torch

__all__ = [
    "CodecConfig",
    "KVGeometry",
    "MemoryConfig",
    "MemoryPolicy",
    "RetrievalConfig",
    "RetrievalMode",
    "SegmentationConfig",
    "dtype_size",
]


def dtype_size(dtype: torch.dtype) -> int:
    """Bytes per element of ``dtype`` (no allocation)."""
    if dtype.is_floating_point:
        return torch.finfo(dtype).bits // 8
    return torch.iinfo(dtype).bits // 8


class MemoryPolicy(str, enum.Enum):
    """What happens to pages once they leave the bounded GPU sliding window."""

    LORE = "lore"
    """Shot-shared low-rank archive with calibrated patch-level retrieval."""

    EXACT_ARCHIVE = "exact_archive"
    """Uncompressed offload archive with ReKV-style mean-key retrieval."""

    WINDOW_ONLY = "window_only"
    """No archive: evicted history is dropped."""


class RetrievalMode(str, enum.Enum):
    """How archived frames are scored against a question."""

    CALIBRATED = "calibrated"
    """Calibrated attention mass ``u_t`` of Eq. (8), softmax over frames."""

    MEAN_KEY = "mean_key"
    """ReKV: dot product of the mean question query with each frame-mean key."""


@dataclass(frozen=True)
class KVGeometry:
    """Shape of the per-page KV cache handed to the memory.

    A *page* is the unit of streaming (one frame, or one merged visual unit of
    Qwen-VL). Its keys/values are ``(num_layers, num_kv_heads, P, head_dim)``
    with ``P <= max_page_tokens``; keys are pre-RoPE.
    """

    num_layers: int
    num_kv_heads: int
    head_dim: int
    max_page_tokens: int
    position_dims: int = 3
    """3 for M-RoPE ``(3, P)`` position ids (Qwen-VL / Qwen-Omni), 1 for 1-D RoPE ``(P,)``."""
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        for name in ("num_layers", "num_kv_heads", "head_dim", "max_page_tokens"):
            if getattr(self, name) < 1:
                raise ValueError(f"KVGeometry.{name} must be positive, got {getattr(self, name)}")
        if self.position_dims not in (1, 3):
            raise ValueError(f"position_dims must be 1 (RoPE) or 3 (M-RoPE), got {self.position_dims}")
        if not self.dtype.is_floating_point:
            raise ValueError(f"KV dtype must be floating point, got {self.dtype}")
        if self.max_page_tokens > torch.iinfo(torch.int16).max:
            raise ValueError("max_page_tokens must fit the int16 residual token index")

    @property
    def element_size(self) -> int:
        return dtype_size(self.dtype)

    def raw_kv_bytes(self, num_tokens: int) -> int:
        """Bytes of uncompressed K and V for ``num_tokens`` tokens across all layers and heads."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * num_tokens * self.element_size


@dataclass(frozen=True)
class CodecConfig:
    """Shot-shared low-rank codec (Sec. 4.1)."""

    key_rank: int = 8
    """``r_K``: rank of the shared pre-RoPE key basis ``B_S^(K)``."""
    value_rank: int = 16
    """``r_V``: rank of the shared value basis ``B_S^(V)`` (typically ``r_K < r_V``)."""
    residual_fraction: float = 1.0 / 16.0
    """Fraction of each page's tokens whose exact key residual ``O_t`` is kept (``ceil(P / 16)``)."""
    storage_dtype: torch.dtype | None = None
    """Dtype of bases, coordinates and residual values; ``None`` keeps the KV dtype."""
    statistics_dtype: torch.dtype = torch.float32
    """Dtype of the precomputed per-page retrieval statistics."""

    def __post_init__(self) -> None:
        if self.key_rank < 1 or self.value_rank < 1:
            raise ValueError("codec ranks must be positive")
        if not 0.0 <= self.residual_fraction <= 1.0:
            raise ValueError(f"residual_fraction must lie in [0, 1], got {self.residual_fraction}")

    def residual_tokens(self, num_tokens: int) -> int:
        """Number of outlier key rows kept for a page of ``num_tokens`` tokens."""
        if self.residual_fraction == 0.0:
            return 0
        return min(num_tokens, math.ceil(num_tokens * self.residual_fraction - 1e-9))

    def storage_dtype_for(self, geometry: KVGeometry) -> torch.dtype:
        return self.storage_dtype or geometry.dtype


@dataclass(frozen=True)
class SegmentationConfig:
    """Error-bounded causal segmentation (Sec. 4.2)."""

    excess_threshold: float = 0.08
    """``tau``: frame ``t`` opens a new segment if ``s_ex(S U {t}) > tau``."""
    drift_threshold: float = 0.10
    """``tau_Delta``: ... or if the single-frame marginal drift ``Delta_t > tau_Delta``."""

    def __post_init__(self) -> None:
        for name in ("excess_threshold", "drift_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")


@dataclass(frozen=True)
class RetrievalConfig:
    """Per-question frame retrieval (Sec. 4.3 and Supp. C)."""

    mode: RetrievalMode = RetrievalMode.CALIBRATED
    top_k: int = 64
    """Maximum number of retrieved pages per layer."""
    token_budget: int | None = None
    """Maximum number of retrieved tokens per layer (``None``: unbounded)."""
    include_window: bool = False
    """Also score the exact pages still resident in the GPU window."""
    value_weighting: bool = True
    """Weight patches by mean-normalised value norms ``w_{t,p}`` (sink suppression)."""
    rms_calibration: bool = True
    """Subtract the isotropic RMS-envelope bonus ``Psi_t(a_t^0)`` (clutter suppression)."""
    smoothing_start_layer: int | None = 8
    """First (0-indexed) layer whose scores are averaged with the previous layer; ``None`` disables."""
    smoothing_alpha: float = 0.5
    """Weight of the current layer in the deep-layer EMA."""
    max_chunk_elements: int = 1 << 25
    """Upper bound on the per-chunk patch-logit tensor (bounds scoring workspace memory)."""

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be positive")
        if self.token_budget is not None and self.token_budget < 0:
            raise ValueError("token_budget must be non-negative")
        if not 0.0 <= self.smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must lie in [0, 1]")

    @classmethod
    def lore(cls, **overrides: object) -> RetrievalConfig:
        """Paper defaults: calibrated patch-level scoring with deep-layer smoothing."""
        return cls(**overrides)  # type: ignore[arg-type]

    @classmethod
    def rekv(cls, **overrides: object) -> RetrievalConfig:
        """ReKV baseline: mean-key dot product, no smoothing."""
        params: dict[str, object] = {"mode": RetrievalMode.MEAN_KEY, "smoothing_start_layer": None}
        params.update(overrides)
        return cls(**params)  # type: ignore[arg-type]


@dataclass(frozen=True)
class MemoryConfig:
    """Complete configuration of a :class:`~lore_omni.memory.StreamingKVMemory`."""

    policy: MemoryPolicy = MemoryPolicy.LORE
    window_pages: int = 16
    """Capacity of the exact GPU sliding window, in pages."""
    device: str | torch.device = "cuda"
    """Compute device; hosts the sink, the window and the open segment's QR state."""
    archive_device: str | torch.device = "cpu"
    """Placement of archived pages (``"cpu"`` for multi-hour streams, or ``"cuda"``)."""
    codec: CodecConfig = field(default_factory=CodecConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    retrieval: RetrievalConfig | None = None
    """Default retrieval; ``None`` picks the policy's natural scorer."""
    arena_block_pages: int = 32
    """Archive storage grows in blocks of this many pages (no reallocation copies)."""
    pin_memory: bool = True
    """Pin host-resident archive blocks for asynchronous host-to-device reads."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy", MemoryPolicy(self.policy))
        if self.window_pages < 1:
            raise ValueError("window_pages must be at least 1")
        if self.arena_block_pages < 1:
            raise ValueError("arena_block_pages must be at least 1")

    def default_retrieval(self) -> RetrievalConfig:
        if self.retrieval is not None:
            return self.retrieval
        if self.policy is MemoryPolicy.EXACT_ARCHIVE:
            return RetrievalConfig.rekv()
        return RetrievalConfig.lore()

    def validate_for(self, geometry: KVGeometry) -> None:
        codec = self.codec
        if max(codec.key_rank, codec.value_rank) > geometry.head_dim:
            raise ValueError(
                f"codec ranks ({codec.key_rank}, {codec.value_rank}) exceed head_dim {geometry.head_dim}"
            )
