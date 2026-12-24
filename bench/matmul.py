"""Time of one MLP projection (896 to 4864 features) for each way of storing the weight.

This is the measurement behind the choice of fp32 as compute dtype on this GPU.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from statistics import median

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from common import Monitor, environment, save
from interleave.quant import quantize_linear
from server import prioritize


def milliseconds(
    work: Callable[[Tensor], Tensor], x: Tensor, rounds: int = 9, calls: int = 20
) -> float:
    for _ in range(5):
        work(x)
    times = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(calls):
            work(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / calls * 1000)
    return round(median(times), 3)


@torch.inference_mode()
def main() -> None:
    prioritize()
    layer = nn.Linear(896, 4864, bias=False, device="cuda")
    fp16, bf16 = layer.weight.half(), layer.weight.bfloat16()
    formats: dict[str, tuple[Callable[[Tensor], Tensor], torch.dtype]] = {
        "fp32": (layer, torch.float32),
        "fp16": (lambda x: F.linear(x, fp16), torch.float16),
        "bf16": (lambda x: F.linear(x, bf16), torch.bfloat16),
        "fp16 stored, fp32 computed": (lambda x: F.linear(x, fp16.float()), torch.float32),
        "int8 stored, fp32 computed": (quantize_linear(layer, "int8"), torch.float32),
        "int4 stored, fp32 computed": (quantize_linear(layer, "int4"), torch.float32),
    }
    rows = {}
    with Monitor() as monitor:
        for tokens in (1, 16, 64, 256):
            x = torch.randn(tokens, 896, device="cuda")
            rows[str(tokens)] = {
                name: milliseconds(work, x.to(dtype)) for name, (work, dtype) in formats.items()
            }
            print(tokens, rows[str(tokens)], flush=True)
    payload = {"environment": environment(), "milliseconds": rows, "machine": monitor.summary()}
    save("matmul", payload)


if __name__ == "__main__":
    main()
