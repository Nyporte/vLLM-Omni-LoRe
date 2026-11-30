"""The wire protocol between the LoRe client and the Stage-0 worker.

Two channels exist, both native to vLLM / vLLM-Omni:

* **Data plane** — every streaming operation is an ordinary vLLM request whose
  ``SamplingParams.extra_args["lore"]`` carries a :class:`LoReRequest`. vLLM
  tokenizes, runs the multimodal processor and schedules it as usual; the
  worker recognises the tag in ``add_requests``.
* **Control plane** — session lifecycle and telemetry use
  ``AsyncOmni.collective_rpc`` with the ``lore_*`` methods of
  :class:`~lore_omni.serving.worker.LoReARWorker`, exchanging the plain
  dictionaries defined here (the engine transport is MessagePack).

This module imports neither vLLM nor torch-heavy runtime code.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import torch

from ..config import CodecConfig, MemoryConfig, MemoryPolicy, RetrievalConfig, SegmentationConfig

__all__ = ["EXTRA_ARGS_KEY", "LoReOp", "LoReRequest", "SessionSpec"]

EXTRA_ARGS_KEY = "lore"
"""Key of the LoRe tag inside ``SamplingParams.extra_args``."""


class LoReOp(enum.StrEnum):
    """What a tagged request does to its session."""

    PREFIX = "prefix"
    """Commit the chat prefix as the session's attention sink (``max_tokens=1``)."""
    INGEST = "ingest"
    """Commit one temporal video unit as one memory page (``max_tokens=1``)."""
    QUERY = "query"
    """Answer a question on a fork: retrieval, prefill and decode never touch committed state."""

    @property
    def mutates_memory(self) -> bool:
        return self is not LoReOp.QUERY


@dataclass(frozen=True)
class LoReRequest:
    """The tag attached to a vLLM request.

    ``op_id`` is chosen by the client (vLLM rewrites request ids internally) and
    names the request's retrieval receipt on the worker.
    """

    session_id: str
    op: LoReOp
    op_id: str

    def extra_args(self) -> dict[str, Any]:
        return {EXTRA_ARGS_KEY: {"session_id": self.session_id, "op": self.op.value, "op_id": self.op_id}}

    @classmethod
    def from_extra_args(cls, extra_args: Mapping[str, Any] | None) -> LoReRequest | None:
        """The tag of a request, or ``None`` for an ordinary vLLM request."""
        tag = (extra_args or {}).get(EXTRA_ARGS_KEY)
        if tag is None:
            return None
        return cls(session_id=str(tag["session_id"]), op=LoReOp(tag["op"]), op_id=str(tag["op_id"]))


@dataclass(frozen=True)
class SessionSpec:
    """Serializable configuration of one session's :class:`~lore_omni.StreamingKVMemory`.

    Paper defaults for Qwen3-VL-4B: ``K8/V16`` ranks, ``tau = 0.08``.
    """

    policy: MemoryPolicy = MemoryPolicy.LORE
    window_pages: int = 12
    """Exact GPU window, in temporal units (one unit = two frames for Qwen-VL)."""
    max_page_tokens: int = 128
    """Largest temporal unit, in tokens (window slots are allocated at this size)."""
    archive_device: str = "cpu"
    key_rank: int = 8
    value_rank: int = 16
    excess_threshold: float = 0.08
    drift_threshold: float = 0.10
    top_k: int = 32
    """Archived units retrieved per layer for each question."""
    token_budget: int | None = None
    """Upper bound on retrieved tokens per layer (``None``: only ``top_k`` limits retrieval)."""
    extras: dict[str, Any] = field(default_factory=dict)
    """Free-form client metadata echoed by ``stats`` (model family, frame size, ...)."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy", MemoryPolicy(self.policy))
        if self.window_pages < 1 or self.max_page_tokens < 1 or self.top_k < 1:
            raise ValueError("window_pages, max_page_tokens and top_k must be positive")

    def memory_config(self, device: torch.device | str) -> MemoryConfig:
        if self.policy is MemoryPolicy.EXACT_ARCHIVE:
            retrieval = RetrievalConfig.rekv(top_k=self.top_k, token_budget=self.token_budget)
        else:
            retrieval = RetrievalConfig.lore(top_k=self.top_k, token_budget=self.token_budget)
        return MemoryConfig(
            policy=self.policy,
            window_pages=self.window_pages,
            device=device,
            archive_device=self.archive_device,
            codec=CodecConfig(key_rank=self.key_rank, value_rank=self.value_rank),
            segmentation=SegmentationConfig(self.excess_threshold, self.drift_threshold),
            retrieval=retrieval,
        )

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "policy": self.policy.value}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SessionSpec:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown SessionSpec fields: {sorted(unknown)}")
        return cls(**dict(data))
