"""The attention seam: where vLLM's decoder layers meet the LoRe runtime.

vLLM's Qwen2 and Qwen3 attention modules (and therefore Qwen2.5-VL and
Qwen3-VL) end in the same two calls::

    q, k = self.rotary_emb(positions, q, k)   # q, k are exactly pre-RoPE here
    attn_output = self.attn(q, k, v)           # paged attention over vLLM's KV cache

:func:`install_lore_seam` wraps those two child modules of every decoder layer,
the same composition vLLM's LoRA support uses for linear layers:

* :class:`LoReRotary` records the pre-RoPE ``q``/``k`` and positions of the
  LoRe rows, then calls the original rotary module;
* :class:`LoReAttention` calls the original paged attention for *all* rows, then
  overwrites the output rows of LoRe requests with LoRe attention.

When the forward carries no LoRe request each wrapper costs one attribute check:
stock vLLM computation, kernels and KV cache are untouched, also for the stock
rows of a mixed batch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from torch import Tensor, nn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.attention.backend import AttentionType

from .ops import HeadGeometry, LayerAttention
from .runtime import LoReRuntime

__all__ = ["LoReAttention", "LoReRotary", "find_decoder_attention", "install_lore_seam"]


class LoReRotary(nn.Module):
    """Stands in for ``self_attn.rotary_emb``."""

    def __init__(self, base_layer: nn.Module, runtime: LoReRuntime, layer: int) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.runtime = runtime
        self.layer = layer

    def forward(self, positions: Tensor, query: Tensor, key: Tensor | None = None, *args: Any, **kwargs: Any):
        if self.runtime.capturing:
            self.runtime.capture(self.layer, positions, query, key)
        return self.base_layer(positions, query, key, *args, **kwargs)


class LoReAttention(nn.Module):
    """Stands in for ``self_attn.attn`` (vLLM's paged :class:`Attention`)."""

    def __init__(self, base_layer: Attention, runtime: LoReRuntime, layer: int) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.runtime = runtime
        self.layer = layer

    def forward(self, query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        output = self.base_layer(query, key, value, *args, **kwargs)
        if self.runtime.capturing:
            self.runtime.attend(self.layer, value, output)
        return output


def find_decoder_attention(model: nn.Module) -> dict[int, nn.Module]:
    """Decoder self-attention modules (``rotary_emb`` + paged ``attn``) by layer index."""
    found: dict[int, nn.Module] = {}
    for module in model.modules():
        attn = getattr(module, "attn", None)
        if not isinstance(attn, Attention) or not hasattr(module, "rotary_emb"):
            continue
        if attn.attn_type != AttentionType.DECODER:
            continue
        index = extract_layer_index(attn.layer_name)
        if index in found:
            raise ValueError(f"two decoder attention modules claim layer {index}")
        found[index] = module
    if sorted(found) != list(range(len(found))):
        raise ValueError(f"decoder layers are not contiguous: {sorted(found)}")
    return found


def install_lore_seam(
    model: nn.Module, runtime_factory: Callable[[Sequence[LayerAttention]], LoReRuntime]
) -> LoReRuntime:
    """Wrap every decoder layer of ``model`` and return the runtime they report to.

    ``runtime_factory(layers)`` builds the :class:`LoReRuntime` from the per-layer
    :class:`~.ops.LayerAttention` views (vLLM rotary module + head geometry).
    """
    modules = find_decoder_attention(model)
    if not modules:
        raise ValueError(f"{type(model).__name__} has no rotary decoder attention layers")
    layers = []
    for index, module in sorted(modules.items()):
        attn: Attention = module.attn
        heads = HeadGeometry(attn.num_heads, attn.num_kv_heads, attn.head_size, float(module.scaling))
        layers.append(LayerAttention(index, module.rotary_emb, heads))
    runtime: LoReRuntime = runtime_factory(layers)
    for index, module in modules.items():
        module.rotary_emb = LoReRotary(module.rotary_emb, runtime, index)
        module.attn = LoReAttention(module.attn, runtime, index)
    return runtime
