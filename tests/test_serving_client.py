"""Client-side pieces of the serving layer: wire protocol, frame pairing, prompts, pipelines."""

from __future__ import annotations

import numpy as np
import pytest
from streamingbench import QWEN2_5_VL, QWEN3_VL

from lore_omni import MemoryPolicy, RetrievalMode
from lore_omni.serving.protocol import EXTRA_ARGS_KEY, LoReOp, LoReRequest, SessionSpec
from lore_omni.serving.video import FramePairer, ModelFamily, QwenVLPrompts, VideoFrame


def frame(value: int = 0, shape: tuple[int, int] = (64, 96)) -> np.ndarray:
    return np.full((*shape, 3), value, dtype=np.uint8)


def test_request_tag_round_trips_through_extra_args():
    request = LoReRequest("sess", LoReOp.INGEST, "ingest-3")
    extra = {"other": 1, **request.extra_args()}
    assert LoReRequest.from_extra_args(extra) == request
    assert LoReRequest.from_extra_args(None) is None
    assert LoReRequest.from_extra_args({"other": 1}) is None
    assert set(extra[EXTRA_ARGS_KEY]) == {"session_id", "op", "op_id"}
    assert LoReOp.PREFIX.mutates_memory and LoReOp.INGEST.mutates_memory and not LoReOp.QUERY.mutates_memory


def test_session_spec_serializes_and_builds_memory_configs():
    spec = SessionSpec(policy="exact_archive", window_pages=8, extras={"model": "qwen3_vl"})
    assert SessionSpec.from_dict(spec.to_dict()) == spec
    assert spec.to_dict()["policy"] == "exact_archive"
    assert spec.memory_config("cpu").retrieval.mode is RetrievalMode.MEAN_KEY
    lore = SessionSpec().memory_config("cpu")
    assert lore.policy is MemoryPolicy.LORE and lore.retrieval.mode is RetrievalMode.CALIBRATED
    assert (lore.codec.key_rank, lore.codec.value_rank, lore.window_pages) == (8, 16, 12)
    with pytest.raises(ValueError, match="unknown SessionSpec fields"):
        SessionSpec.from_dict({"policy": "lore", "windowpages": 3})
    with pytest.raises(ValueError):
        SessionSpec(window_pages=0)


def test_frame_pairer_commits_pairs_and_keeps_one_pending_frame():
    pairer = FramePairer()
    assert pairer.push(frame(1), 0.0) is None
    assert pairer.pending is not None and pairer.pending.pts == 0.0
    first, second = pairer.push(frame(2), 2.0)
    assert (first.pts, second.pts) == (0.0, 2.0) and int(second.rgb[0, 0, 0]) == 2
    assert pairer.pending is None
    assert pairer.push(frame(3), 4.0) is None and pairer.frames == 3
    with pytest.raises(ValueError, match="strictly increasing"):
        pairer.push(frame(), 4.0)
    with pytest.raises(ValueError, match="shape changed"):
        pairer.push(frame(shape=(32, 32)), 6.0)
    with pytest.raises(ValueError, match="uint8"):
        pairer.push(frame().astype(np.float32), 6.0)
    # A rejected frame leaves the pending frame in place; the next real frame pairs with it.
    assert pairer.push(frame(4), 6.0)[0].pts == 4.0


def _tokenizer(path):
    if not path.exists():
        pytest.skip(f"{path} is not available")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)


def test_qwen3_vl_prompts_cut_the_chat_template():
    prompts = QwenVLPrompts(_tokenizer(QWEN3_VL), ModelFamily.QWEN3_VL)
    assert prompts.prefix == "<|im_start|>user\n"
    assert prompts.suffix("Why?") == "Why?<|im_end|>\n<|im_start|>assistant\n"

    unit = (VideoFrame(frame(), 0.0), VideoFrame(frame(), 2.5))
    prompt = prompts.unit_prompt(unit)
    clip, metadata = prompt["multi_modal_data"]["video"][0]
    assert clip.shape == (2, 64, 96, 3)
    # vLLM's Qwen3-VL timestamp is frames_indices / fps averaged over the pair: here (0 + 2.5) / 2.
    assert metadata["frames_indices"] == [0, 2500] and metadata["fps"] == 1000.0
    assert not metadata["do_sample_frames"]

    question = prompts.question_prompt("Why?", VideoFrame(frame(), 4.0))
    assert question["prompt"] == prompts.unit_placeholder + "Why?<|im_end|>\n<|im_start|>assistant\n"
    clip, metadata = question["multi_modal_data"]["video"][0]
    assert clip.shape[0] == 2 and metadata["frames_indices"] == [4000, 4000]  # timestamp <4.0 seconds>
    assert "multi_modal_data" not in prompts.question_prompt("Why?")


def test_qwen2_5_vl_prompts_keep_the_system_prompt_in_the_sink():
    prompts = QwenVLPrompts(_tokenizer(QWEN2_5_VL), ModelFamily.QWEN2_5_VL)
    assert prompts.prefix.startswith("<|im_start|>system\n") and prompts.prefix.endswith("<|im_start|>user\n")
    assert prompts.unit_placeholder == "<|vision_start|><|video_pad|><|vision_end|>"
    unit = (VideoFrame(frame(), 0.0), VideoFrame(frame(), 2.0))
    clip, metadata = prompts.unit_prompt(unit)["multi_modal_data"]["video"][0]
    assert clip.shape[0] == 2 and metadata["frames_indices"] == [0, 2000]


def test_pipelines_register_idempotently():
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES

    from lore_omni.plugin import register
    from lore_omni.serving.pipelines import QWEN2_5_VL_PIPELINE, QWEN3_VL_PIPELINE

    register()
    register()
    assert OMNI_PIPELINES["qwen3_vl"] is QWEN3_VL_PIPELINE
    assert OMNI_PIPELINES["qwen2_5_vl"] is QWEN2_5_VL_PIPELINE
    (stage,) = QWEN3_VL_PIPELINE.stages
    assert stage.final_output and stage.owns_tokenizer and stage.requires_multimodal_data
