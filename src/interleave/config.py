from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Policy = Literal["continuous", "static"]
Quantization = Literal["none", "int8", "int4"]


@dataclass(frozen=True)
class ModelConfig:
    """The subset of a Hugging Face `config.json` that the model code reads."""

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    attention_bias: bool
    qk_norm: bool

    @classmethod
    def from_dir(cls, path: Path) -> ModelConfig:
        raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        model_type = raw["model_type"]
        if model_type not in ("qwen2", "qwen3"):
            raise ValueError(f"unsupported model_type {model_type!r}; expected qwen2 or qwen3")
        if raw.get("use_sliding_window"):
            raise ValueError("sliding window attention is not implemented")
        # transformers 5 moved rope_theta into a nested dict; accept both layouts.
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("RoPE scaling is not implemented")
        return cls(
            model_type=model_type,
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=raw["num_attention_heads"],
            num_kv_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"],
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=rope.get("rope_theta", raw.get("rope_theta", 10000.0)),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            max_position_embeddings=raw["max_position_embeddings"],
            attention_bias=raw.get("attention_bias", model_type == "qwen2"),
            qk_norm=model_type == "qwen3",
        )


@dataclass(frozen=True)
class EngineConfig:
    """Scheduling and memory limits. See docs/design.md for how they interact."""

    num_blocks: int = 2048
    block_size: int = 16
    max_num_seqs: int = 16
    # Upper bound on tokens computed in one forward pass. Prefills are cut into chunks that fit
    # in whatever the running decodes leave over.
    max_tokens_per_step: int = 256
    max_model_len: int = 4096
    max_waiting: int = 512
    # Fraction of blocks kept free when admitting, so running requests can grow a little before
    # anyone has to be preempted.
    watermark: float = 0.01
    prefix_caching: bool = True
    policy: Policy = "continuous"
    # Longest prompt-lookup draft per sequence per step. 0 turns speculation off.
    max_draft_tokens: int = 0

    def __post_init__(self) -> None:
        if self.block_size < 1 or self.num_blocks < 1 or self.max_num_seqs < 1:
            raise ValueError("block_size, num_blocks and max_num_seqs must be positive")
        if self.max_tokens_per_step < self.max_num_seqs * (1 + self.max_draft_tokens):
            raise ValueError(
                "max_tokens_per_step must leave room for one decode (and its draft) per sequence"
            )
