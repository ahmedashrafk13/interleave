"""Writes a tiny, randomly initialised model in the Hugging Face layout.

It produces nonsense, but it goes through every code path without a download, so the tests, CI and
the quick start use it.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def write_tiny_model(path: Path, model_type: str = "qwen2", seed: int = 0) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tokenizer.add_special_tokens([AddedToken(t, special=True) for t in special])
    tokenizer.save(str(path / "tokenizer.json"))

    hidden, inner, layers, heads, kv_heads, vocab = 64, 128, 2, 4, 2, 272
    head_dim = hidden // heads
    eos = len(alphabet) + 2
    config = {
        "architectures": [{"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM"}[model_type]],
        "model_type": model_type,
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inner,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 2048,
        "tie_word_embeddings": True,
        "eos_token_id": eos,
    }
    settings = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "<|im_end|>",
        "chat_template": CHAT_TEMPLATE,
    }
    for name, content in (
        ("config.json", config),
        ("generation_config.json", {"eos_token_id": [eos, len(alphabet)]}),
        ("tokenizer_config.json", settings),
    ):
        (path / name).write_text(json.dumps(content, indent=2), encoding="utf-8")

    generator = torch.Generator().manual_seed(seed)

    def random(*shape: int, std: float = 0.15) -> torch.Tensor:
        return torch.randn(shape, generator=generator) * std

    weights = {
        "model.embed_tokens.weight": random(vocab, hidden, std=0.5),
        "model.norm.weight": torch.ones(hidden),
    }
    bias = model_type == "qwen2"
    for i in range(layers):
        prefix = f"model.layers.{i}."
        weights[prefix + "input_layernorm.weight"] = torch.ones(hidden)
        weights[prefix + "post_attention_layernorm.weight"] = torch.ones(hidden)
        for name, out in (("q", hidden), ("k", kv_heads * head_dim), ("v", kv_heads * head_dim)):
            weights[f"{prefix}self_attn.{name}_proj.weight"] = random(out, hidden)
            if bias:
                weights[f"{prefix}self_attn.{name}_proj.bias"] = random(out)
        weights[prefix + "self_attn.o_proj.weight"] = random(hidden, hidden)
        if not bias:
            weights[prefix + "self_attn.q_norm.weight"] = torch.ones(head_dim)
            weights[prefix + "self_attn.k_norm.weight"] = torch.ones(head_dim)
        weights[prefix + "mlp.gate_proj.weight"] = random(inner, hidden)
        weights[prefix + "mlp.up_proj.weight"] = random(inner, hidden)
        weights[prefix + "mlp.down_proj.weight"] = random(hidden, inner)
    save_file(weights, path / "model.safetensors", metadata={"format": "pt"})
    return path
