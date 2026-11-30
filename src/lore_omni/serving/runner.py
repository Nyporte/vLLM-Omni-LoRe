"""``LoReARModelRunner``: vLLM-Omni's autoregressive model runner with a LoRe runtime.

The subclass adds exactly four hooks to :class:`OmniARModelRunner` (MR V2):

=====================  =====================================================================
``load_model``         install the attention seam and build the :class:`LoReRuntime`
``add_requests``       register requests tagged ``SamplingParams.extra_args["lore"]``
``finish_requests``    free fork-local answer caches of finished / aborted / preempted requests
``_call_model``        publish the LoRe rows of the batch for the duration of the eager forward
=====================  =====================================================================

Scheduling, sampling, detokenization, the multimodal encoder (ViT + deepstack),
M-RoPE position computation and paged attention all stay vLLM's. Dummy, profiling
and warm-up forwards carry no tagged request and pass straight through.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.core.sched.output import SchedulerOutput
from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner

from .attention import install_lore_seam
from .ops import LayerAttention
from .protocol import LoReRequest
from .runtime import LoReRuntime

__all__ = ["LoReARModelRunner", "attach_runtime"]

logger = logging.getLogger(__name__)


def _unsupported(vllm_config: VllmConfig) -> str | None:
    if envs.VLLM_BATCH_INVARIANT:
        # Batch-invariant mode overrides torch matmul for every dtype, including the codec's FP64 algebra.
        return "VLLM_BATCH_INVARIANT=1 replaces the FP64 matmul the LoRe codec relies on"
    compilation = vllm_config.compilation_config
    if compilation.mode != CompilationMode.NONE or compilation.cudagraph_mode != CUDAGraphMode.NONE:
        return "LoRe attention runs in eager mode; start the engine with enforce_eager=True"
    parallel = vllm_config.parallel_config
    if parallel.tensor_parallel_size * parallel.pipeline_parallel_size != 1:
        return "LoRe sessions need tensor_parallel_size == pipeline_parallel_size == 1"
    model_config = vllm_config.model_config
    if model_config.uses_mrope and model_config.mrope_num_dims != 3:
        return f"unsupported M-RoPE with {model_config.mrope_num_dims} position channels"
    return None


def attach_runtime(model: nn.Module, vllm_config: VllmConfig, device: torch.device) -> LoReRuntime:
    """Install the seam on ``model``, or return a disabled runtime (stock model untouched)."""
    reason = _unsupported(vllm_config)
    if reason is not None:
        logger.warning("LoRe disabled on this engine: %s", reason)
        return LoReRuntime.disabled(reason)
    model_config = vllm_config.model_config

    def build(layers: Sequence[LayerAttention]) -> LoReRuntime:
        position_dims = 3 if model_config.uses_mrope else 1
        return LoReRuntime(layers, position_dims=position_dims, dtype=model_config.dtype, device=device)

    runtime = install_lore_seam(model, build)
    logger.info("LoRe seam installed on %d decoder layers of %s", len(runtime.layers), type(model).__name__)
    return runtime


def unit_tokens(mm_features: Sequence[Any]) -> int:
    """Prompt tokens up to the end of the last multimodal placeholder (a folded video unit)."""
    return max((f.mm_position.offset + f.mm_position.length for f in mm_features), default=0)


class LoReARModelRunner(OmniARModelRunner):
    """Autoregressive Stage-0 runner hosting LoRe sessions."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lore = LoReRuntime.disabled("the model is not loaded yet")

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        super().load_model(*args, **kwargs)
        self.lore = attach_runtime(self.get_model(), self.vllm_config, self.device)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        super().add_requests(scheduler_output)
        for new in scheduler_output.scheduled_new_reqs:
            params = new.sampling_params
            request = LoReRequest.from_extra_args(params.extra_args if params is not None else None)
            if request is None:
                continue
            assert params is not None
            self.lore.admit(
                new.req_id,
                request,
                prompt_tokens=len(new.prefill_token_ids),
                unit_tokens=unit_tokens(new.mm_features),
                max_tokens=params.max_tokens or 1,
            )

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        super().finish_requests(scheduler_output)
        self.lore.release(scheduler_output.finished_req_ids | (scheduler_output.preempted_req_ids or set()))

    def _call_model(self, model_inputs: dict[str, Any], *, input_batch: Any, batch_desc: Any) -> Any:
        with self.lore.forward(input_batch):
            return super()._call_model(model_inputs, input_batch=input_batch, batch_desc=batch_desc)
