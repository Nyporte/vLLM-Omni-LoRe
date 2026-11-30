"""StreamingBench ``sample_203`` fixtures for the end-to-end serving tests.

Protocol of the paper's StreamingBench runs: frames decoded at 0.5 FPS with
their actual PTS, longest edge 384; a question at ``cutoff`` sees every frame
with ``pts < cutoff``; greedy decoding of at most 16 tokens; the answer is the
first option letter.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("LORE_DATA", Path.home() / "Data"))
QWEN3_VL = Path(os.environ.get("LORE_QWEN3_VL", DATA / "Models/Qwen/Qwen3-VL-4B-Instruct"))
QWEN2_5_VL = Path(os.environ.get("LORE_QWEN2_5_VL", DATA / "Models/Qwen/Qwen2.5-VL-7B-Instruct"))
SAMPLE_203 = Path(
    os.environ.get("LORE_SAMPLE_203", DATA / "Datasets/StreamingBench/real_time_visual/sample_203/video.mp4")
)

SAMPLE_FPS = 0.5
MAX_EDGE = 384
INSTRUCTION = "Answer with only the letter A, B, C, or D."
_ANSWER = re.compile(r"^\s*(?:\(?|[Aa]nswer\s*:\s*)?([ABCD])(?:[\s.)]|$)")


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]
    answer: str
    cutoff: float

    @property
    def prompt(self) -> str:
        return "\n".join([self.text, *self.options, INSTRUCTION])


SAMPLE_203_QUESTIONS = (
    Question(
        "How many studs does each yellow interlocking block placed by the hand have?",
        ("A. Eight.", "B. Sixteen.", "C. Four.", "D. Twelve."),
        "A",
        15.0,
    ),
    Question(
        "How many interlocking blocks are positioned in a straight line by the hand?",
        ("A. Three.", "B. Five.", "C. Seven.", "D. Four."),
        "D",
        19.0,
    ),
    Question(
        "What is the color of the block that the hand is reaching for right now?",
        ("A. Yellow.", "B. Orange.", "C. Green.", "D. Blue."),
        "C",
        76.0,
    ),
    Question(
        "What color is the brick first added after the initial blue bricks form a two-layered structure?",
        ("A. Green.", "B. Yellow.", "C. Orange.", "D. Red."),
        "A",
        134.0,
    ),
    Question(
        "What is the sequence of bricks added to the structure after the blue bricks?",
        (
            "A. Green, yellow, orange.",
            "B. Yellow, green, orange.",
            "C. Orange, yellow, green.",
            "D. Green, orange, yellow.",
        ),
        "A",
        141.0,
    ),
)


def parse_choice(text: str) -> str | None:
    match = _ANSWER.match(text)
    return match.group(1) if match else None


def decode_frames(
    path: Path, *, fps: float = SAMPLE_FPS, max_edge: int = MAX_EDGE, until: float | None = None
):
    """The first decoded frame at or after every ``k / fps`` second, with its actual PTS."""
    import av
    import cv2

    frames: list[tuple[np.ndarray, float]] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        next_time = 0.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pts = float(frame.pts * stream.time_base)
            if until is not None and pts >= until:
                break
            if pts + 1e-6 < next_time:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            height, width = rgb.shape[:2]
            scale = max_edge / max(height, width)
            if scale < 1:
                size = (round(width * scale), round(height * scale))
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            frames.append((np.ascontiguousarray(rgb), pts))
            next_time = len(frames) / fps
    return frames
