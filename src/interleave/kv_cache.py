from __future__ import annotations

import torch
from torch import Tensor

from interleave.config import ModelConfig


class KVCache:
    """One preallocated tensor per layer.

    Layout is (2 * heads, blocks, block_size, head_dim), keys first and then values. Selecting a
    list of blocks along the second dimension yields (.., batch * blocks, block_size, head_dim),
    which reshapes straight into the (heads, batch, length, head_dim) that attention wants, so
    reading a paged cache costs one copy and no transposes.
    """

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.heads = config.num_kv_heads
        shape = (2 * self.heads, num_blocks, block_size, config.head_dim)
        self.pools = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_layers)
        ]

    @property
    def num_bytes(self) -> int:
        return sum(pool.numel() * pool.element_size() for pool in self.pools)

    def copy_blocks(self, copies: dict[int, int]) -> None:
        if not copies:
            return
        device = self.pools[0].device
        target = torch.tensor(list(copies.keys()), device=device)
        source = torch.tensor(list(copies.values()), device=device)
        for pool in self.pools:
            # The right side is gathered in full before anything is written, so a block that is
            # both a source and a target is read first.
            pool[:, target] = pool[:, source]

    def write(self, layer: int, blocks: Tensor, offsets: Tensor, kv: Tensor) -> None:
        """Store (2 * heads, tokens, head_dim) entries at the given block and offset per token."""
        self.pools[layer][:, blocks, offsets] = kv

    def read(self, layer: int, table: Tensor) -> tuple[Tensor, Tensor]:
        """Gather (batch, blocks) block ids into two (heads, batch, length, head_dim) tensors."""
        batch, width = table.shape
        _, _, size, dim = self.pools[layer].shape
        kv = self.pools[layer].index_select(1, table.flatten())
        k, v = kv.view(2, self.heads, batch, width * size, dim).unbind(0)
        return k, v
