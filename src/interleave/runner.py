"""Turns a scheduler plan into tensors and runs the model on them."""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby

import torch
from torch import Tensor

from interleave.config import EngineConfig
from interleave.kv_cache import KVCache
from interleave.lora import LoraAdapter, LoraBatch
from interleave.model import AttentionGroup, Decoder, ForwardBatch
from interleave.scheduler import ScheduledTokens, StepPlan


class ModelRunner:
    def __init__(self, model: Decoder, config: EngineConfig) -> None:
        self.model = model
        self.block_size = config.block_size
        weight = model.embed_tokens.weight
        self.device = weight.device
        self.cache = KVCache(
            model.config, config.num_blocks, config.block_size, weight.device, weight.dtype
        )
        self.share = model.config.num_heads // model.config.num_kv_heads
        self.adapters: dict[str, LoraAdapter] = {}

    def run(self, plan: StepPlan) -> tuple[Tensor, list[tuple[ScheduledTokens, int]]]:
        """Execute one iteration.

        Returns logits, and for every item that needs sampling the index of its first logits row.
        An item with drafts has one row per draft plus one.
        """
        self.cache.copy_blocks(plan.copies)
        items = sorted(plan.items, key=lambda item: len(item.tokens))
        rows = []
        at = num_rows = 0
        logit_rows: list[int] = []
        for item in items:
            at += len(item.tokens)
            if item.reaches_end:
                rows.append((item, num_rows))
                logit_rows.extend(range(at - 1 - item.num_draft, at))
                num_rows += 1 + item.num_draft
        return self.model(self._build(items, logit_rows), self.cache), rows

    def _build(self, items: list[ScheduledTokens], logit_rows: list[int]) -> ForwardBatch:
        size = self.block_size
        tokens: list[int] = []
        positions: list[int] = []
        blocks: list[int] = []
        by_adapter: dict[str, list[int]] = defaultdict(list)
        for item in items:
            span = range(item.start, item.start + len(item.tokens))
            if item.seq.request.adapter is not None:
                by_adapter[item.seq.request.adapter].extend(
                    range(len(tokens), len(tokens) + len(span))
                )
            tokens.extend(item.tokens)
            positions.extend(span)
            blocks.extend(item.seq.blocks[p // size] for p in span)

        shapes = []
        tables: list[int] = []
        for length, group in groupby(items, key=lambda item: len(item.tokens)):
            members = list(group)
            used = [item.seq.blocks[: (item.start + length - 1) // size + 1] for item in members]
            width = max(len(b) for b in used)
            for b in used:
                # Padding points at block 0. Its contents are hidden by the mask.
                tables.extend(b + [0] * (width - len(b)))
            shapes.append((len(members), length, width))

        # Everything crosses to the device in one transfer; many small ones cost more than the
        # attention itself.
        parts = [tokens, positions, blocks, logit_rows, tables, *by_adapter.values()]
        flat = torch.tensor([v for part in parts for v in part])
        moved = torch.split(flat.to(self.device), [len(part) for part in parts])
        t_tokens, t_positions, t_blocks, t_rows, t_tables, *t_lora = moved

        groups = []
        start = at = 0
        for batch, length, width in shapes:
            table = t_tables[at : at + batch * width].view(batch, width)
            last = t_positions[start : start + batch * length].view(batch, 1, length, 1)
            mask = torch.arange(width * size, device=self.device) <= last
            mask = mask.expand(batch, self.share, length, width * size)
            mask = mask.reshape(1, batch, self.share * length, width * size)
            groups.append(AttentionGroup(start, batch, length, table, mask))
            start += batch * length
            at += batch * width
        lora = LoraBatch(
            [(self.adapters[name], idx) for name, idx in zip(by_adapter, t_lora, strict=True)]
        )
        return ForwardBatch(
            t_tokens, t_positions, t_blocks, t_positions % size, groups, t_rows, lora
        )
