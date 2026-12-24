"""Qwen2 / Qwen3 decoder written for serving.

The hidden states of all scheduled tokens live in one flat (tokens, hidden) tensor, whatever
request they belong to. Norms, projections and MLPs do not care about sequence boundaries, so they
run on the flat tensor. Only attention needs to know who is who, and it runs once per
`AttentionGroup`: sequences that contribute the same number of new tokens share a call. This is
the selective batching of the Orca paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from interleave.config import ModelConfig, Quantization
from interleave.kv_cache import KVCache
from interleave.lora import LoraBatch
from interleave.quant import quantize_linear


@dataclass
class AttentionGroup:
    """`batch` sequences with `length` new tokens each, stored contiguously in the flat batch."""

    start: int
    batch: int
    length: int
    table: Tensor  # (batch, blocks), padded with block 0
    mask: Tensor  # (1, batch, query heads per kv head * length, blocks * block_size)


@dataclass
class ForwardBatch:
    tokens: Tensor
    positions: Tensor
    write_blocks: Tensor
    write_offsets: Tensor
    groups: list[AttentionGroup]
    logit_rows: Tensor
    lora: LoraBatch = field(default_factory=LoraBatch)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Squares overflow fp16 above 256, so the norm is computed in fp32.
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary position embedding to (tokens, heads, head_dim)."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer: int) -> None:
        super().__init__()
        self.layer = layer
        self.heads = config.num_heads
        self.kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        bias = config.attention_bias
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps) if config.qk_norm else None

    def forward(
        self, x: Tensor, batch: ForwardBatch, cache: KVCache, cos: Tensor, sin: Tensor
    ) -> Tensor:
        n = x.shape[0]
        lora, prefix = batch.lora, f"layers.{self.layer}.self_attn."
        q = lora.add(prefix + "q_proj", x, self.q_proj(x)).view(n, self.heads, self.head_dim)
        k = lora.add(prefix + "k_proj", x, self.k_proj(x)).view(n, self.kv_heads, self.head_dim)
        v = lora.add(prefix + "v_proj", x, self.v_proj(x)).view(n, self.kv_heads, self.head_dim)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        qk = rotate(torch.cat((q, k), dim=1), cos, sin)
        q, k = qk[:, : self.heads], qk[:, self.heads :]
        kv = torch.cat((k, v), dim=1).transpose(0, 1)
        cache.write(self.layer, batch.write_blocks, batch.write_offsets, kv)
        out = torch.cat([self._attend(q, group, cache) for group in batch.groups])
        return lora.add(prefix + "o_proj", out, self.o_proj(out))

    def _attend(self, q: Tensor, group: AttentionGroup, cache: KVCache) -> Tensor:
        b, t = group.batch, group.length
        k, v = cache.read(self.layer, group.table)
        # Several query heads share each key/value head. Instead of repeating keys and values to
        # match, the sharing heads are laid out as extra query positions.
        share = self.heads // self.kv_heads
        q = q[group.start : group.start + b * t]
        q = q.view(b, t, self.kv_heads, share, self.head_dim).permute(2, 0, 3, 1, 4)
        q = q.reshape(self.kv_heads, b, share * t, self.head_dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=group.mask)
        out = out.view(self.kv_heads, b, share, t, self.head_dim).permute(1, 3, 0, 2, 4)
        return out.reshape(b * t, self.heads * self.head_dim)


class MLP(nn.Module):
    def __init__(self, config: ModelConfig, layer: int) -> None:
        super().__init__()
        self.prefix = f"layers.{layer}.mlp."
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor, lora: LoraBatch) -> Tensor:
        gate = lora.add(self.prefix + "gate_proj", x, self.gate_proj(x))
        up = lora.add(self.prefix + "up_proj", x, self.up_proj(x))
        h = F.silu(gate) * up
        return lora.add(self.prefix + "down_proj", h, self.down_proj(h))


class Layer(nn.Module):
    def __init__(self, config: ModelConfig, layer: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, layer)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config, layer)

    def forward(
        self, x: Tensor, batch: ForwardBatch, cache: KVCache, cos: Tensor, sin: Tensor
    ) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), batch, cache, cos, sin)
        out: Tensor = x + self.mlp(self.post_attention_layernorm(x), batch.lora)
        return out


class Decoder(nn.Module):
    """Module names match the Hugging Face checkpoint, so weights load without a mapping table."""

    cos: Tensor
    sin: Tensor

    def __init__(self, config: ModelConfig, max_len: int) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Layer(config, i) for i in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.max_len = max_len

    def init_rope(self, device: torch.device, dtype: torch.dtype) -> None:
        dim = self.config.head_dim
        steps = torch.arange(0, dim, 2, device=device).float() / dim
        inv_freq = 1.0 / (self.config.rope_theta**steps)
        angles = torch.outer(torch.arange(self.max_len, device=device).float(), inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos", angles.cos().to(dtype), persistent=False)
        self.register_buffer("sin", angles.sin().to(dtype), persistent=False)

    @torch.inference_mode()
    def forward(self, batch: ForwardBatch, cache: KVCache) -> Tensor:
        """Return fp32 logits for the rows named in `batch.logit_rows`."""
        x = self.embed_tokens(batch.tokens)
        cos = self.cos[batch.positions].unsqueeze(1)
        sin = self.sin[batch.positions].unsqueeze(1)
        for layer in self.layers:
            x = layer(x, batch, cache, cos, sin)
        logits: Tensor = self.lm_head(self.norm(x[batch.logit_rows]))
        return logits.float()


def load_model(
    path: Path,
    device: torch.device,
    dtype: torch.dtype,
    max_len: int,
    quantization: Quantization = "none",
) -> Decoder:
    """Build the model and copy the checkpoint to the device one tensor at a time.

    Quantization happens afterwards, on the device, so the unquantized model has to fit once.
    """
    config = ModelConfig.from_dir(path)
    with torch.device("meta"):
        model = Decoder(config, max_len)
    model.eval().requires_grad_(False)

    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    missing = {name for name, _ in model.named_parameters()}
    for file in files:
        with safe_open(file, framework="pt") as weights:
            for name in weights.keys():  # noqa: SIM118
                target = name.removeprefix("model.")
                if target == "lm_head.weight" and config.tie_word_embeddings:
                    continue
                if target not in missing:
                    raise ValueError(f"unexpected weight {name!r} in {file.name}")
                module_name, _, leaf = target.rpartition(".")
                module = model.get_submodule(module_name)
                expected = getattr(module, leaf).shape
                tensor = weights.get_tensor(name)
                if tensor.shape != expected:
                    raise ValueError(f"{name} has shape {tensor.shape}, expected {expected}")
                tensor = tensor.to(device=device, dtype=dtype)
                setattr(module, leaf, nn.Parameter(tensor, requires_grad=False))
                missing.discard(target)
    if missing:
        raise ValueError(f"checkpoint is missing weights: {sorted(missing)[:5]}")
    if config.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    if quantization != "none":
        _quantize(model, quantization)
    model.init_rope(device, dtype)
    return model


def _quantize(model: Decoder, scheme: Quantization) -> None:
    # The embedding doubles as the output head and is left alone: it is a table lookup on the way
    # in, and rounding it on the way out changes the logits directly.
    for layer in model.layers:
        for parent in (layer.get_submodule("self_attn"), layer.get_submodule("mlp")):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    setattr(parent, name, quantize_linear(child, scheme))


def weight_bytes(model: nn.Module) -> int:
    seen: dict[int, int] = {}
    for tensor in (*model.parameters(), *model.buffers()):
        seen[tensor.data_ptr()] = tensor.numel() * tensor.element_size()
    return sum(seen.values())


def lora_shapes(config: ModelConfig) -> dict[str, tuple[int, int]]:
    """(in_features, out_features) of every module a LoRA adapter may target."""
    hidden, inner = config.hidden_size, config.intermediate_size
    q_out, kv_out = config.num_heads * config.head_dim, config.num_kv_heads * config.head_dim
    per_layer = {
        "self_attn.q_proj": (hidden, q_out),
        "self_attn.k_proj": (hidden, kv_out),
        "self_attn.v_proj": (hidden, kv_out),
        "self_attn.o_proj": (q_out, hidden),
        "mlp.gate_proj": (hidden, inner),
        "mlp.up_proj": (hidden, inner),
        "mlp.down_proj": (inner, hidden),
    }
    return {
        f"layers.{i}.{name}": shape
        for i in range(config.num_layers)
        for name, shape in per_layer.items()
    }
