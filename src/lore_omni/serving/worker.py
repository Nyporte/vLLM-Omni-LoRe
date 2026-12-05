"""``LoReARWorker``: the Stage-0 GPU worker, plus LoRe's control-plane RPC surface.

Selected with the engine argument ``worker_cls="lore_omni.serving.worker.LoReARWorker"``
and reached from the client with ``AsyncOmni.collective_rpc(method="lore_...",
stage_ids=[0])``. Arguments and results are plain dictionaries (MessagePack).
"""

from __future__ import annotations

from typing import Any

from vllm_omni.worker.gpu_ar_worker import GPUARWorker

from .protocol import SessionSpec
from .runner import LoReARModelRunner
from .runtime import LoReRuntime

__all__ = ["LoReARWorker"]


class LoReARWorker(GPUARWorker):
    model_runner_cls = LoReARModelRunner

    @property
    def lore(self) -> LoReRuntime:
        return self.model_runner.lore

    def lore_create_session(self, session_id: str, spec: dict[str, Any]) -> dict[str, Any]:
        return self.lore.create_session(session_id, SessionSpec.from_dict(spec))

    def lore_close_session(self, session_id: str) -> dict[str, Any]:
        return self.lore.close_session(session_id)

    def lore_session_stats(self, session_id: str) -> dict[str, Any]:
        return self.lore.session_stats(session_id)

    def lore_session_summary(self, session_id: str) -> dict[str, Any]:
        return self.lore.session_summary(session_id)

    def lore_receipt(self, session_id: str, op_id: str) -> dict[str, Any] | None:
        return self.lore.receipt(session_id, op_id)

    def lore_runtime_stats(self) -> dict[str, Any]:
        return self.lore.stats()
