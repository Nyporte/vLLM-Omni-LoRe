"""vLLM-Omni pipeline topologies for the Qwen vision-language models LoRe serves.

vLLM-Omni resolves an engine's stage graph from ``OMNI_PIPELINES[model_type]``.
Qwen3-VL and Qwen2.5-VL are single-stage text generators there: one
autoregressive ``LLM_AR`` stage that owns the tokenizer, consumes multimodal
data and emits detokenized text. The topology carries no LoRe specifics — the
LoRe worker is an engine argument (``worker_cls``), so the same pipeline also
serves stock requests on a stock worker.
"""

from __future__ import annotations

import logging

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, register_pipeline
from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

__all__ = ["QWEN2_5_VL_PIPELINE", "QWEN3_VL_PIPELINE", "register_pipelines"]

logger = logging.getLogger(__name__)


def _vision_language_pipeline(model_type: str, model_arch: str) -> PipelineConfig:
    return PipelineConfig(
        model_type=model_type,
        model_arch=model_arch,
        hf_architectures=(model_arch,),
        stages=(
            StagePipelineConfig(
                stage_id=0,
                model_stage="llm",
                execution_type=StageExecutionType.LLM_AR,
                supports_native_mrv2_data_plane=True,
                final_output=True,
                final_output_type="text",
                owns_tokenizer=True,
                requires_multimodal_data=True,
                engine_output_type="text",
                sampling_constraints={"detokenize": True},
            ),
        ),
    )


QWEN3_VL_PIPELINE = _vision_language_pipeline("qwen3_vl", "Qwen3VLForConditionalGeneration")
QWEN2_5_VL_PIPELINE = _vision_language_pipeline("qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration")


def register_pipelines() -> None:
    """Register the topologies; idempotent, and never clobbers an upstream definition."""
    for pipeline in (QWEN3_VL_PIPELINE, QWEN2_5_VL_PIPELINE):
        current = OMNI_PIPELINES.get(pipeline.model_type)
        if current is pipeline:
            continue
        if current is not None:
            logger.info("vLLM-Omni already defines the %s pipeline; keeping it", pipeline.model_type)
            continue
        register_pipeline(pipeline)
