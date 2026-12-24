from __future__ import annotations

import torch
from torch import nn

from interleave.config import EngineConfig
from interleave.engine import Engine
from interleave.quant import dequantize_int4, quantize_int4, quantize_int8, quantize_linear
from interleave.request import Request, SamplingParams


def test_int8_error_is_at_most_half_a_step() -> None:
    weight = torch.randn(16, 64) * torch.logspace(-3, 2, 16)[:, None]
    codes, scale = quantize_int8(weight)
    assert codes.dtype == torch.int8
    assert ((codes * scale - weight).abs() <= scale * 0.5001).all()


def test_int4_error_is_bounded_and_extremes_are_exact() -> None:
    weight = torch.randn(16, 64) * torch.logspace(-3, 2, 16)[:, None]
    weight[0, :32] = 0
    packed, scale = quantize_int4(weight)
    assert packed.numel() == weight.numel() // 2
    restored = dequantize_int4(packed, scale)
    step = scale.abs().expand(-1, -1, 32).reshape(16, 64)
    # Half a step everywhere, except opposite the extreme value, where the range stops at 7.
    assert ((restored - weight).abs() <= step * 1.0001).all()
    groups, exact = restored.view(16, 2, 32), weight.view(16, 2, 32)
    index = exact.abs().argmax(2, keepdim=True)
    torch.testing.assert_close(groups.gather(2, index), exact.gather(2, index))
    assert (restored[0, :32] == 0).all()


def test_quantized_layers_compute_the_same_product_as_their_expanded_weight() -> None:
    torch.manual_seed(0)
    layer = nn.Linear(64, 8)
    x = torch.randn(5, 64)
    with torch.no_grad():
        exact = layer(x)
        errors = {
            scheme: (quantize_linear(layer, scheme)(x) - exact).norm() / exact.norm()
            for scheme in ("int8", "int4")
        }
    assert errors["int8"] < 0.01 < errors["int4"] < 0.15


def test_quantized_model_serves(tiny_path) -> None:
    for scheme in ("int8", "int4"):
        config = EngineConfig(num_blocks=16, max_model_len=128)
        engine = Engine.from_pretrained(tiny_path, config, device="cpu", quantization=scheme)
        params = SamplingParams(max_tokens=8, ignore_eos=True)
        assert len(engine.generate([Request("r", [1, 2, 3], params)])["r"][0]) == 8
