"""Weight-only quantization.

`int8` and `int4` are written in plain PyTorch: the weight is stored small and expanded to fp16
inside every forward call. That saves memory but costs time, because the expansion is extra work
on top of the same fp16 matrix product. `int4-fused` uses the CUDA kernel that ships with PyTorch,
which expands and multiplies in one pass, and is there to show what a fused kernel buys.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from interleave.config import Quantization

GROUP = 32


def quantize_int8(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric, one scale per output row."""
    w = weight.float()
    scale = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w / scale).clamp(-127, 127).to(torch.int8), scale


def quantize_int4(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric, one scale per group of 32 weights in a row, two weights per byte.

    Four signed bits cover -8..7. As in llama.cpp's Q4_0, the scale's sign is chosen so that the
    largest weight of the group lands on -8, which uses the full range.
    """
    rows, cols = weight.shape
    if cols % GROUP:
        raise ValueError(f"int4 needs a multiple of {GROUP} input features, got {cols}")
    w = weight.float().view(rows, cols // GROUP, GROUP)
    extreme = w.gather(2, w.abs().argmax(2, keepdim=True))
    scale = extreme / -8
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    codes = (torch.round(w / scale).clamp(-8, 7) + 8).to(torch.uint8).view(rows, cols // 2, 2)
    return codes[..., 0] | (codes[..., 1] << 4), scale


def dequantize_int4(packed: Tensor, scale: Tensor) -> Tensor:
    rows, half = packed.shape
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).to(scale.dtype)
    return ((codes - 8).view(rows, half * 2 // GROUP, GROUP) * scale).view(rows, half * 2)


class Int8Linear(nn.Module):
    codes: Tensor
    scale: Tensor

    def __init__(self, source: nn.Linear) -> None:
        super().__init__()
        codes, scale = quantize_int8(source.weight)
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale.to(source.weight.dtype))
        self.bias = source.bias

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.codes.to(x.dtype) * self.scale, self.bias)


class Int4Linear(nn.Module):
    packed: Tensor
    scale: Tensor

    def __init__(self, source: nn.Linear) -> None:
        super().__init__()
        packed, scale = quantize_int4(source.weight)
        self.register_buffer("packed", packed)
        self.register_buffer("scale", scale.to(source.weight.dtype))
        self.bias = source.bias

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, dequantize_int4(self.packed, self.scale), self.bias)


def quantize_linear(source: nn.Linear, scheme: Quantization) -> nn.Module:
    if scheme == "int8":
        return Int8Linear(source)
    if scheme == "int4":
        return Int4Linear(source)
    raise ValueError(f"unknown quantization {scheme!r}")
