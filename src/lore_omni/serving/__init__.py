"""LoRe sessions served natively by vLLM-Omni (Stage 2).

Extension seams, all public vLLM / vLLM-Omni extension points:

=============================  =========================================================
``vllm.general_plugins``       :func:`lore_omni.plugin.register` adds the Qwen3-VL /
                               Qwen2.5-VL single-stage pipelines (:mod:`.pipelines`)
engine arg ``worker_cls``      :class:`.worker.LoReARWorker` (``GPUARWorker`` subclass):
                               ``model_runner_cls`` + the ``lore_*`` RPC methods
``model_runner_cls``           :class:`.runner.LoReARModelRunner` (``OmniARModelRunner``):
                               ``load_model`` / ``add_requests`` / ``finish_requests`` /
                               ``_call_model``
decoder ``rotary_emb``/``attn``  :mod:`.attention` wrappers (composition, like LoRA layers)
``SamplingParams.extra_args``  the per-request :class:`.protocol.LoReRequest` tag
``collective_rpc``             session lifecycle and telemetry
=============================  =========================================================

Worker-side state lives in :mod:`.runtime` (sessions, the per-forward step) and
:mod:`.ops` (prefix / ingest / query attention). The client lives in
:mod:`.engine` and :mod:`.video`; the ``lore-omni serve`` application in :mod:`.app`
(HTTP), :mod:`.stream` (``WS /v1/video/chat/stream``) and :mod:`.frames`.
Importing this package does not import vLLM.
"""

from .protocol import EXTRA_ARGS_KEY, LoReOp, LoReRequest, SessionSpec

__all__ = ["EXTRA_ARGS_KEY", "LoReOp", "LoReRequest", "SessionSpec"]
