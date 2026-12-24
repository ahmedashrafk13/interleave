"""LoRA adapters in PEFT format, applied per token so one batch can mix adapters."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor

_KEY = re.compile(r"^base_model\.model\.(?:model\.)?(layers\..+)\.lora_(A|B)\.weight$")
_UNSUPPORTED = (
    "use_dora",
    "fan_in_fan_out",
    "modules_to_save",
    "rank_pattern",
    "alpha_pattern",
    "trainable_token_indices",
)


@dataclass(frozen=True)
class LoraAdapter:
    name: str
    scaling: float
    # Module name such as "layers.0.self_attn.q_proj" -> (A transposed, B transposed)
    weights: dict[str, tuple[Tensor, Tensor]]

    @classmethod
    def load(
        cls,
        name: str,
        path: Path,
        shapes: dict[str, tuple[int, int]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> LoraAdapter:
        """Read `adapter_config.json` and `adapter_model.safetensors`.

        `shapes` maps each module that may carry an adapter to (in_features, out_features).
        Anything this code would silently get wrong is refused instead.
        """
        config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
        if config.get("peft_type") != "LORA":
            raise ValueError(f"{path}: peft_type is {config.get('peft_type')!r}, expected 'LORA'")
        for key in _UNSUPPORTED:
            if config.get(key):
                raise ValueError(f"{path}: {key} is not supported")
        if config.get("bias", "none") != "none":
            raise ValueError(f"{path}: adapters that change biases are not supported")
        rank = config["r"]
        scaling = config["lora_alpha"] / (rank**0.5 if config.get("use_rslora") else rank)

        halves: dict[str, dict[str, Tensor]] = {}
        for key, tensor in load_file(path / "adapter_model.safetensors").items():
            match = _KEY.match(key)
            if match is None or match[1] not in shapes:
                raise ValueError(f"{path}: adapter targets an unsupported weight {key!r}")
            halves.setdefault(match[1], {})[match[2]] = tensor

        weights = {}
        for module, pair in halves.items():
            n_in, n_out = shapes[module]
            if set(pair) != {"A", "B"}:
                raise ValueError(f"{path}: {module} has only one of lora_A and lora_B")
            if pair["A"].shape != (rank, n_in) or pair["B"].shape != (n_out, rank):
                raise ValueError(f"{path}: {module} does not fit the base model")
            weights[module] = (
                pair["A"].T.contiguous().to(device, dtype),
                pair["B"].T.contiguous().to(device, dtype),
            )
        return cls(name, scaling, weights)


@dataclass
class LoraBatch:
    """Which flat token rows use which adapter in this iteration."""

    parts: list[tuple[LoraAdapter, Tensor]] = field(default_factory=list)

    def add(self, module: str, x: Tensor, y: Tensor) -> Tensor:
        """Add each adapter's update for `module` to the rows of `y` that asked for it."""
        for adapter, rows in self.parts:
            pair = adapter.weights.get(module)
            if pair is not None:
                delta = (x[rows] @ pair[0]) @ pair[1]
                y.index_add_(0, rows, delta, alpha=adapter.scaling)
        return y
