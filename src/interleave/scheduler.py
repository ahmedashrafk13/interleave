"""Decides, once per model iteration, which tokens of which sequences are computed next.

Three ideas, each from a paper:

* Iteration-level scheduling (Orca): requests join and leave the batch between iterations.
* Chunked prefill with decodes first (Sarathi-Serve): each iteration has a token budget. Running
  decodes take their share first and long prompts are cut to fit what is left, so a long prompt
  does not stall everyone else.
* Paged KV memory with preemption (vLLM): blocks are allocated as sequences grow. When they run
  out, the most recently arrived sequence is evicted and recomputed later.

Like `blocks.py`, this module knows nothing about tensors, so it can be tested on its own.
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from interleave.blocks import BlockAllocator
from interleave.config import EngineConfig
from interleave.request import Request, Sequence

DraftFn = Callable[[Sequence, int], list[int]]


class QueueFull(Exception):
    pass


class RequestTooLong(ValueError):
    pass


@dataclass
class ScheduledTokens:
    """Compute `tokens` for `seq`, starting at position `start`."""

    seq: Sequence
    start: int
    tokens: list[int]
    # How many of `tokens`, counted from the end, are guesses that still need verification.
    num_draft: int = 0

    @property
    def reaches_end(self) -> bool:
        """True if the last logits are needed to choose the next token."""
        return self.start + len(self.tokens) - self.num_draft == len(self.seq.tokens)


@dataclass
class StepPlan:
    items: list[ScheduledTokens] = field(default_factory=list)
    # Copy-on-write work to do before the forward pass, as destination -> source. Keyed by
    # destination because a block can be freed and handed out again within one step, and then
    # only the latest copy into it matters.
    copies: dict[int, int] = field(default_factory=dict)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return sum(len(item.tokens) for item in self.items)


class Scheduler:
    def __init__(self, config: EngineConfig, draft: DraftFn | None = None) -> None:
        self.config = config
        self.allocator = BlockAllocator(config.num_blocks)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self.prefix_queries = 0
        self.prefix_hits = 0
        self._draft = draft
        self._next_order = 0

    # Request lifecycle

    def add(self, request: Request) -> Sequence:
        """Queue a request, or refuse it now if it could never run or the queue is full."""
        total = len(request.prompt) + request.params.max_tokens
        capacity = min(self.config.max_model_len, self.config.num_blocks * self.config.block_size)
        if total > capacity:
            raise RequestTooLong(
                f"prompt ({len(request.prompt)}) plus max_tokens ({request.params.max_tokens}) "
                f"is {total} tokens; the limit is {capacity}"
            )
        if request.params.n > self.config.max_num_seqs:
            raise RequestTooLong(f"n may not exceed {self.config.max_num_seqs}")
        if len(self.waiting) >= self.config.max_waiting:
            raise QueueFull(f"{len(self.waiting)} requests are already waiting")
        request.order = self._next_order
        self._next_order += 1
        seq = Sequence(request)
        self.waiting.append(seq)
        return seq

    def finish(self, seq: Sequence) -> None:
        """Give back everything a sequence holds, whether it is running or waiting."""
        if seq.running:
            self.running.remove(seq)
            seq.running = False
        else:
            self.waiting.remove(seq)
        self.allocator.release(seq.blocks)
        seq.blocks = []

    def fork(self, parent: Sequence) -> list[Sequence]:
        """Split a sequence whose prompt is computed into the request's `n` outputs.

        The children share every block. The first one to append to the partly filled last block
        gets its own copy of it.
        """
        children = [parent.fork(i + 1) for i in range(parent.pending_forks)]
        parent.pending_forks = 0
        for child in children:
            self.allocator.share(child.blocks)
            self._insert_running(child)
        return children

    def advance(self, seq: Sequence, num_tokens: int) -> None:
        """Record that KV entries for `num_tokens` more tokens are valid."""
        size = self.config.block_size
        first_new = seq.num_computed // size
        seq.num_computed += num_tokens
        if not self.config.prefix_caching:
            return
        full = seq.num_computed // size
        digests = seq.digests(full, size)
        for i in range(first_new, full):
            self.allocator.publish(seq.blocks[i], digests[i])

    # One iteration

    def schedule(self) -> StepPlan:
        plan = StepPlan()
        budget = self.config.max_tokens_per_step

        for seq in [s for s in self.running if s.remaining == 1]:
            if not seq.running:
                continue  # evicted while making room for an older sequence
            draft = self._propose(seq)
            if draft and not self._reserve(seq, len(seq.tokens) + len(draft), plan):
                draft = []  # never evict someone for the sake of a guess
            if not self._reserve_or_preempt(seq, len(seq.tokens), plan):
                continue
            tokens = [seq.tokens[-1], *draft]
            plan.items.append(ScheduledTokens(seq, seq.num_computed, tokens, len(draft)))
            budget -= len(tokens)

        # Admitting right after an eviction would hand the freed blocks to a newcomer.
        if not plan.preempted:
            self._admit(plan)

        planned = {id(item.seq) for item in plan.items}
        for seq in self.running:
            if budget <= 0:
                break
            if id(seq) in planned:
                continue
            chunk = min(seq.remaining, budget)
            tokens = seq.tokens[seq.num_computed : seq.num_computed + chunk]
            plan.items.append(ScheduledTokens(seq, seq.num_computed, tokens))
            budget -= chunk
        return plan

    def _admit(self, plan: StepPlan) -> None:
        if self.config.policy == "static" and self.running:
            return  # request-level batching: wait until the whole batch has drained
        reserve = int(self.config.watermark * self.config.num_blocks)
        while self.waiting:
            seq = self.waiting[0]
            seats = sum(1 + s.pending_forks for s in self.running)
            if seats + 1 + seq.pending_forks > self.config.max_num_seqs:
                return
            cached, num_computed = self._match_prefix(seq)
            needed = self._blocks_for(len(seq.tokens)) - len(cached)
            needed += sum(self.allocator.is_idle(b) for b in cached)
            if num_computed < len(cached) * self.config.block_size:
                needed += 1  # the last cached block will be copied before it is written
            if needed > self.allocator.num_free - (reserve if self.running else 0):
                return
            self.waiting.popleft()
            self.allocator.share(cached)
            seq.blocks = cached
            seq.num_computed = num_computed
            if seq.num_preemptions == 0:
                seq.request.cached_tokens = num_computed
                self.prefix_queries += len(seq.tokens)
                self.prefix_hits += num_computed
            self._insert_running(seq)
            # The whole prompt is reserved up front, so a half-computed prompt is never stuck
            # waiting for memory held by another half-computed prompt.
            if not self._reserve(seq, len(seq.tokens), plan):
                raise AssertionError("admission check and reservation disagree")

    def _match_prefix(self, seq: Sequence) -> tuple[list[int], int]:
        if not self.config.prefix_caching:
            return [], 0
        size = self.config.block_size
        cached = self.allocator.lookup(seq.digests(len(seq.tokens) // size, size))
        # At least one token must be computed to get logits for the next one.
        return cached, min(len(cached) * size, len(seq.tokens) - 1)

    def _propose(self, seq: Sequence) -> list[int]:
        if self._draft is None:
            return []
        # One token per step comes from the model itself, hence the minus one.
        room = seq.request.params.max_tokens - seq.num_output - 1
        limit = min(self.config.max_draft_tokens, room)
        return self._draft(seq, limit) if limit > 0 else []

    # Memory

    def _blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.config.block_size)

    def _reserve(self, seq: Sequence, end: int, plan: StepPlan) -> bool:
        """Make positions [num_computed, end) backed by blocks this sequence may write to."""
        first = seq.num_computed // self.config.block_size
        shared = [
            i
            for i in range(first, len(seq.blocks))
            if not self.allocator.is_writable(seq.blocks[i])
        ]
        grow = max(0, self._blocks_for(end) - len(seq.blocks))
        if len(shared) + grow > self.allocator.num_free:
            return False
        fresh = self.allocator.allocate(len(shared) + grow)
        for i in shared:
            source, target = seq.blocks[i], fresh.pop()
            plan.copies[target] = source
            seq.blocks[i] = target
            self.allocator.release([source])
        seq.blocks.extend(fresh)
        return True

    def _reserve_or_preempt(self, seq: Sequence, end: int, plan: StepPlan) -> bool:
        while not self._reserve(seq, end, plan):
            victim = self.running[-1]
            self._preempt(victim, plan)
            if victim is seq:
                return False
        return True

    def _preempt(self, seq: Sequence, plan: StepPlan) -> None:
        plan.items = [item for item in plan.items if item.seq is not seq]
        plan.preempted.append(seq)
        self.running.remove(seq)
        seq.running = False
        self.allocator.release(seq.blocks)
        seq.blocks = []
        seq.num_computed = 0
        seq.num_preemptions += 1
        self.num_preemptions += 1
        position = bisect.bisect([s.sort_key for s in self.waiting], seq.sort_key)
        self.waiting.insert(position, seq)

    def _insert_running(self, seq: Sequence) -> None:
        seq.running = True
        bisect.insort(self.running, seq, key=lambda s: s.sort_key)
