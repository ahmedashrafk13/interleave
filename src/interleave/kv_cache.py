from __future__ import annotations

import torch
from torch import Tensor

from interleave.config import ModelConfig


class KVCache:
    """One preallocated tensor per layer for keys and one for values.

    Layout is (heads, blocks, block_size, head_dim). Selecting a list of blocks along the second
    dimension yields (heads, batch * blocks, block_size, head_dim), which reshapes straight into
    the (heads, batch, length, head_dim) that attention wants, so reading a paged cache costs one
    copy and no transposes.
    """

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.block_size = block_size
        shape = (config.num_kv_heads, num_blocks, block_size, config.head_dim)
        self.keys = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_layers)
        ]
        self.values = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_layers)
        ]

    @staticmethod
    def bytes_per_block(config: ModelConfig, block_size: int, dtype: torch.dtype) -> int:
        per_token = 2 * config.num_layers * config.num_kv_heads * config.head_dim
        return per_token * block_size * dtype.itemsize

    def copy_blocks(self, copies: dict[int, int]) -> None:
        if not copies:
            return
        device = self.keys[0].device
        target = torch.tensor(list(copies.keys()), device=device)
        source = torch.tensor(list(copies.values()), device=device)
        for pool in (*self.keys, *self.values):
            # The right side is gathered in full before anything is written, so a block that is
            # both a source and a target is read first.
            pool[:, target] = pool[:, source]

    def write(self, layer: int, blocks: Tensor, offsets: Tensor, k: Tensor, v: Tensor) -> None:
        """Store (heads, tokens, head_dim) entries at the given block and offset per token."""
        self.keys[layer][:, blocks, offsets] = k
        self.values[layer][:, blocks, offsets] = v

    def read(self, layer: int, table: Tensor) -> tuple[Tensor, Tensor]:
        """Gather (batch, blocks) block ids into two (heads, batch, length, head_dim) tensors."""
        batch, width = table.shape
        flat = table.flatten()
        heads, _, size, dim = self.keys[layer].shape
        shape = (heads, batch, width * size, dim)
        k = self.keys[layer].index_select(1, flat).view(shape)
        v = self.values[layer].index_select(1, flat).view(shape)
        return k, v
