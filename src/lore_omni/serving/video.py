"""Client-side video units: frame pairing, decoded-PTS clocks and Qwen-VL prompts.

A Qwen-VL temporal patch spans two frames, so the stream is committed in
*units* of two consecutive frames. An unmatched trailing frame is *pending*: a
question asked meanwhile shows it to the model as a provisional unit (padded to
a pair by repeating it, as Qwen-VL pads any odd-length clip) without committing
it, and the next real frame pairs with the original pending frame.

:class:`QwenVLPrompts` cuts the model's own chat template around its single
video placeholder into the pieces LoRe commits separately::

    <prefix>  =  "<|im_start|>user\\n"                 -> LoReOp.PREFIX (the sink)
    <unit>    =  one 2-frame video item               -> LoReOp.INGEST (one page)
    <suffix>  =  "{question}<|im_end|>\\n<|im_start|>assistant\\n"
                 (optionally after a provisional unit) -> LoReOp.QUERY

Qwen3-VL folds the timestamp text into every unit (``<12.5 seconds>`` +
``<|vision_start|>`` + patches + ``<|vision_end|>``). Its timestamps are
computed by vLLM's processor from ``frames_indices / fps``; giving it a
millisecond clock (``fps=1000``, ``frames_indices=round(pts * 1000)``) makes
them the decoded presentation times of the actual frames.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["FramePairer", "ModelFamily", "QwenVLPrompts", "VideoFrame"]

VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"
VIDEO_TOKEN = "<|video_pad|>"
PTS_CLOCK_HZ = 1000.0


@dataclass(frozen=True)
class VideoFrame:
    """One decoded RGB frame (``uint8 (H, W, 3)``) and its presentation time in seconds."""

    rgb: np.ndarray
    pts: float


class FramePairer:
    """Groups a strictly time-ordered frame stream into committed two-frame units."""

    def __init__(self) -> None:
        self.pending: VideoFrame | None = None
        self.last_pts: float | None = None
        self.shape: tuple[int, ...] | None = None
        self.frames = 0

    def push(self, rgb: np.ndarray, pts: float) -> tuple[VideoFrame, VideoFrame] | None:
        """Accept one frame; return the completed unit, if this frame completes one."""
        rgb = np.asarray(rgb)
        pts = float(pts)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"expected a uint8 (H, W, 3) RGB frame, got {rgb.dtype} {rgb.shape}")
        if self.shape is not None and rgb.shape != self.shape:
            raise ValueError(f"frame shape changed within the stream: {self.shape} -> {rgb.shape}")
        if not math.isfinite(pts) or pts < 0 or (self.last_pts is not None and pts <= self.last_pts):
            raise ValueError(f"frame PTS must be finite, non-negative and strictly increasing, got {pts}")
        frame = VideoFrame(rgb.copy(), pts)
        self.shape, self.last_pts = rgb.shape, pts
        self.frames += 1
        if self.pending is None:
            self.pending = frame
            return None
        unit, self.pending = (self.pending, frame), None
        return unit


class ModelFamily(enum.StrEnum):
    QWEN3_VL = "qwen3_vl"
    QWEN2_5_VL = "qwen2_5_vl"

    @property
    def vision_alignment(self) -> int:
        """Pixels per merged vision token edge (``patch_size * spatial_merge_size``) of the released models."""
        return {ModelFamily.QWEN3_VL: 32, ModelFamily.QWEN2_5_VL: 28}[self]


def _qwen3_unit_placeholder() -> str:
    """The prompt text vLLM expands into exactly one Qwen3-VL unit.

    Transformers >= 5.10 processors expand only the bare video token into
    ``<t seconds><|vision_start|>...<|vision_end|>`` per temporal patch (and
    vLLM follows), keeping the template's outer markers; older ones expand the
    whole ``<|vision_start|><|video_pad|><|vision_end|>`` triplet.
    """
    from transformers import ProcessorMixin
    from transformers.models.qwen3_vl import Qwen3VLProcessor

    overrides = getattr(Qwen3VLProcessor, "replace_video_token", None) not in (
        None,
        getattr(ProcessorMixin, "replace_video_token", None),
    )
    return VIDEO_TOKEN if overrides else VIDEO_PLACEHOLDER


class QwenVLPrompts:
    """vLLM prompts for the three LoRe operations, cut from the model's chat template."""

    def __init__(self, tokenizer: Any, family: ModelFamily | str) -> None:
        self.family = ModelFamily(family)
        self.tokenizer = tokenizer
        self.prefix, _ = self._split("")
        self.unit_placeholder = (
            _qwen3_unit_placeholder() if self.family is ModelFamily.QWEN3_VL else VIDEO_PLACEHOLDER
        )

    def _split(self, question: str) -> tuple[str, str]:
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if text.count(VIDEO_PLACEHOLDER) != 1:
            raise ValueError(
                f"the {self.family.value} chat template must render exactly one video placeholder"
            )
        prefix, suffix = text.split(VIDEO_PLACEHOLDER)
        return prefix, suffix

    def suffix(self, question: str) -> str:
        prefix, suffix = self._split(question)
        if prefix != self.prefix:
            raise ValueError("the question changed the committed chat prefix")
        return suffix

    def video_item(self, frames: tuple[VideoFrame, ...]) -> Any:
        """One ``multi_modal_data["video"]`` item for one (possibly provisional) unit.

        A lone provisional frame is padded to a temporal patch by repeating it,
        frame index included — the processors' own odd-length padding, done here
        because recent ones reject single-frame clips.
        """
        if len(frames) == 1:
            frames = (frames[0], frames[0])
        clip = np.stack([f.rgb for f in frames])
        # Both families take the same metadata; only Qwen3-VL turns it into timestamp text.
        indices = [round(f.pts * PTS_CLOCK_HZ) for f in frames]
        if frames[0] is not frames[1] and indices[0] == indices[1]:
            raise ValueError("frame PTS closer than the 1 ms timestamp clock")
        metadata = {
            "fps": PTS_CLOCK_HZ,
            "total_num_frames": indices[-1] + 1,
            "duration": (indices[-1] + 1) / PTS_CLOCK_HZ,
            "frames_indices": indices,
            "video_backend": "lore_omni",
            "do_sample_frames": False,
        }
        return clip, metadata

    def prefix_prompt(self) -> dict[str, Any]:
        return {"prompt": self.prefix}

    def unit_prompt(self, unit: tuple[VideoFrame, VideoFrame]) -> dict[str, Any]:
        return {"prompt": self.unit_placeholder, "multi_modal_data": {"video": [self.video_item(unit)]}}

    def question_prompt(self, question: str, provisional: VideoFrame | None = None) -> dict[str, Any]:
        suffix = self.suffix(question)
        if provisional is None:
            return {"prompt": suffix}
        return {
            "prompt": self.unit_placeholder + suffix,
            "multi_modal_data": {"video": [self.video_item((provisional,))]},
        }

    def full_prompt(self, question: str, frames: tuple[VideoFrame, ...]) -> dict[str, Any]:
        """A stock single-request prompt over a whole clip (no LoRe), for baselines."""
        prefix, suffix = self._split(question)
        return {
            "prompt": prefix + VIDEO_PLACEHOLDER + suffix,
            "multi_modal_data": {"video": [self.video_item(frames)]},
        }
