"""Wire frames to model frames: decode JPEG / PNG and fit them to a session's page budget.

A Qwen-VL temporal unit holds one merged vision token per ``alignment x alignment``
pixel cell (``patch_size * spatial_merge_size``: 32 for Qwen3-VL, 28 for
Qwen2.5-VL), plus a few text tokens (vision markers and, for Qwen3-VL, the
``<t seconds>`` timestamp). :func:`fit_frame_size` picks the largest
aspect-preserving, alignment-multiple size whose unit fits
``SessionSpec.max_page_tokens`` (and an optional longest-edge cap), so the
processor never resizes again and the worker never sees an oversized unit —
whatever the camera resolution.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np

__all__ = ["UNIT_TEXT_TOKENS", "FrameFitter", "decode_image", "fit_frame_size"]

UNIT_TEXT_TOKENS = 12
"""Tokens reserved per unit for text: 2 vision markers + a Qwen3-VL timestamp.

Qwen tokenizers split digits, so ``<99999.9 seconds>`` is 10 tokens; frames with
a PTS of :data:`MAX_PTS_S` or more are rejected, which keeps the bound exact.
"""

MAX_PTS_S = 100_000.0

MAX_FRAME_PIXELS = 8192 * 8192
"""Decoded frames larger than this are rejected before allocation (decompression-bomb guard)."""


def fit_frame_size(
    height: int, width: int, *, alignment: int, max_tokens: int, max_edge: int | None = None
) -> tuple[int, int]:
    """Largest ``(h, w)`` multiple of ``alignment`` (aspect kept up to grid rounding) with ``(h/a)*(w/a) <= max_tokens``.

    Frames are only ever shrunk, apart from rounding each edge to the nearest grid cell.
    """
    if height < 1 or width < 1:
        raise ValueError(f"empty frame {height}x{width}")
    if max_tokens < 1:
        raise ValueError("the page budget leaves no room for vision tokens")
    scale = 1.0 if not max_edge else min(1.0, max_edge / max(height, width))

    def grid(s: float) -> tuple[int, int]:
        return max(1, round(height * s / alignment)), max(1, round(width * s / alignment))

    rows, cols = grid(scale)
    while rows * cols > max_tokens:
        scale *= min(0.99, math.sqrt(max_tokens / (rows * cols)))
        rows, cols = grid(scale)
    return rows * alignment, cols * alignment


def decode_image(data: bytes) -> np.ndarray:
    """Decode a JPEG / PNG / WebP image into ``uint8 (H, W, 3)`` RGB."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > MAX_FRAME_PIXELS:
            raise ValueError(f"frame of {image.width}x{image.height} pixels is too large")
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


@dataclass(frozen=True)
class FrameFitter:
    """Decodes wire frames into model frames of one session."""

    alignment: int
    max_tokens: int
    """Vision-token budget of one unit: ``max_page_tokens - UNIT_TEXT_TOKENS``."""
    max_edge: int | None = None

    @classmethod
    def for_page(cls, *, alignment: int, max_page_tokens: int, max_edge: int | None) -> FrameFitter:
        budget = max_page_tokens - UNIT_TEXT_TOKENS
        if budget < 1:
            raise ValueError(f"max_page_tokens must exceed {UNIT_TEXT_TOKENS} (unit text tokens)")
        return cls(alignment, budget, max_edge)

    def size(self, height: int, width: int) -> tuple[int, int]:
        return fit_frame_size(
            height, width, alignment=self.alignment, max_tokens=self.max_tokens, max_edge=self.max_edge
        )

    def __call__(self, data: bytes) -> np.ndarray:
        """Decode and fit one frame (bicubic, with PIL's reducing gap); CPU-bound: run it off the event loop."""
        rgb = decode_image(data)
        height, width = self.size(*rgb.shape[:2])
        if (height, width) == rgb.shape[:2]:
            return rgb
        from PIL import Image

        image = Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC, reducing_gap=2.0)
        return np.asarray(image, dtype=np.uint8)
