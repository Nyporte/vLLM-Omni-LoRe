"""Synthetic pre-RoPE KV streams with controlled shot structure."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from lore_omni import KVGeometry, PageKV

QWEN3_VL_4B = dict(num_layers=36, num_kv_heads=8, head_dim=128, max_page_tokens=94, position_dims=3)
"""Qwen3-VL-4B: 36 layers, 8 KV heads, d=128, P=94 tokens per two-frame visual unit."""


def random_orthonormal(*shape: int, generator: torch.Generator, device: torch.device) -> Tensor:
    """``(*batch, d, k)`` matrices with orthonormal columns."""
    gaussian = torch.randn(*shape, generator=generator, device=device, dtype=torch.float64)
    return torch.linalg.qr(gaussian).Q


class ShotStream:
    """Pages whose K/V rows live in a per-shot channel subspace.

    Within a shot every page draws fresh random coefficients (patch content
    moves freely) but keeps the shot's principal axes, as in Finding 2 of the
    paper. ``new_shot`` jumps to an independent subspace (a scene cut).
    """

    def __init__(
        self,
        geometry: KVGeometry,
        *,
        key_spectrum: Sequence[float],
        value_spectrum: Sequence[float],
        noise: float = 0.0,
        seed: int = 0,
        device: torch.device | str = "cuda",
    ) -> None:
        self.geometry = geometry
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.key_spectrum = torch.tensor(key_spectrum, dtype=torch.float64, device=self.device)
        self.value_spectrum = torch.tensor(value_spectrum, dtype=torch.float64, device=self.device)
        self.noise = noise
        self.position = 0
        self.frame_index = 0
        self.new_shot()

    @classmethod
    def low_rank(cls, geometry: KVGeometry, key_rank: int, value_rank: int, **kwargs: object) -> ShotStream:
        """Shots spanning exactly ``key_rank`` / ``value_rank`` dimensions (plus optional noise)."""
        return cls(geometry, key_spectrum=[1.0] * key_rank, value_spectrum=[1.0] * value_rank, **kwargs)  # type: ignore[arg-type]

    @classmethod
    def power_law(
        cls, geometry: KVGeometry, key_alpha: float = 1.0, value_alpha: float = 0.6, **kwargs: object
    ) -> ShotStream:
        """Full-rank shots with power-law spectra (keys decay faster than values, Finding 3)."""
        index = torch.arange(1, geometry.head_dim + 1, dtype=torch.float64)
        return cls(
            geometry,
            key_spectrum=(index**-key_alpha).tolist(),
            value_spectrum=(index**-value_alpha).tolist(),
            **kwargs,  # type: ignore[arg-type]
        )

    def new_shot(self) -> None:
        g = self.geometry
        lead = (g.num_layers, g.num_kv_heads, g.head_dim)
        self.key_axes = random_orthonormal(
            *lead, len(self.key_spectrum), generator=self.generator, device=self.device
        )
        self.value_axes = random_orthonormal(
            *lead, len(self.value_spectrum), generator=self.generator, device=self.device
        )

    def _rows(self, axes: Tensor, spectrum: Tensor, tokens: int) -> Tensor:
        g = self.geometry
        coeff = torch.randn(
            g.num_layers,
            g.num_kv_heads,
            tokens,
            spectrum.numel(),
            generator=self.generator,
            device=self.device,
            dtype=torch.float64,
        )
        rows = (coeff * spectrum) @ axes.mT
        if self.noise:
            rows = rows + self.noise * torch.randn(
                rows.shape, generator=self.generator, device=self.device, dtype=torch.float64
            )
        return rows.to(g.dtype)

    def page(self, tokens: int | None = None) -> PageKV:
        g = self.geometry
        tokens = tokens or g.max_page_tokens
        keys = self._rows(self.key_axes, self.key_spectrum, tokens)
        values = self._rows(self.value_axes, self.value_spectrum, tokens)
        positions = mrope_positions(self.frame_index, self.position, tokens, g.position_dims, self.device)
        self.position += tokens
        self.frame_index += 1
        return PageKV(keys, values, positions)

    def shots(self, lengths: Sequence[int]) -> list[PageKV]:
        pages = []
        for index, length in enumerate(lengths):
            if index:
                self.new_shot()
            pages.extend(self.page() for _ in range(length))
        return pages


def mrope_positions(frame: int, start: int, tokens: int, position_dims: int, device: torch.device) -> Tensor:
    """Position ids for one page: 1-D ``(P,)`` or Qwen-style M-RoPE ``(3, P)`` (t, h, w)."""
    if position_dims == 1:
        return torch.arange(start, start + tokens, device=device)
    side = max(1, int(tokens**0.5))
    flat = torch.arange(tokens, device=device)
    return torch.stack([torch.full_like(flat, start + frame), start + flat // side, start + flat % side])
