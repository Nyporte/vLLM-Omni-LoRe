"""vLLM general-plugin entry point (``vllm.general_plugins``).

Registration only *adds* vLLM-Omni pipeline topologies for Qwen3-VL and
Qwen2.5-VL (see :mod:`lore_omni.serving.pipelines`). It patches nothing: LoRe
attention is opt-in per engine through
``worker_cls="lore_omni.serving.worker.LoReARWorker"`` and per request through
``SamplingParams.extra_args["lore"]``. vLLM may call this in several processes
and several times; it is idempotent.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Called by vLLM when it loads general plugins."""
    try:
        from .serving.pipelines import register_pipelines
    except ImportError:  # vllm-omni is not installed: the memory engine still works standalone
        logger.debug("lore_omni: vllm-omni unavailable, no pipelines registered")
        return
    register_pipelines()
