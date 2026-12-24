"""Scheduler tests against a simulated memory.

`Simulator` stands in for the GPU. For every slot of every block it stores a digest of the whole
context that produced the entry, which is what a real KV entry depends on. Before "computing" a
token it reads the sequence's context back through its blocks. A missing copy-on-write, a stale
prefix hit or a block shared by mistake therefore shows up as a wrong read, not just as odd
bookkeeping.
"""

from __future__ import annotations

import random
from itertools import count

import pytest
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

from interleave.blocks import BlockAllocator
from interleave.config import EngineConfig
from interleave.request import Request, SamplingParams, Sequence
from interleave.scheduler import QueueFull, RequestTooLong, Scheduler, StepPlan


class Simulator:
    def __init__(self, config: EngineConfig, seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.config = config
        self.scheduler = Scheduler(config, self._draft)
        self.memory: dict[tuple[int, int], int] = {}
        self.live: list[Sequence] = []
        self.finished: list[Sequence] = []
        self.steps = 0

    def _draft(self, seq: Sequence, limit: int) -> list[int]:
        return [self.rng.randrange(3) for _ in range(self.rng.randint(0, limit))]

    @staticmethod
    def context(seq: Sequence, tokens: list[int], position: int) -> int:
        request = seq.request
        return hash((request.adapter, request.cache_salt, tuple(tokens[: position + 1])))

    def add(self, **kwargs) -> Sequence:
        seq = self.scheduler.add(request(**kwargs))
        self.live.append(seq)
        return seq

    def cancel(self, seq: Sequence) -> None:
        for s in [s for s in self.live if s.request is seq.request]:
            self.scheduler.finish(s)
            self.live.remove(s)

    def step(self) -> StepPlan:
        self.steps += 1
        plan = self.scheduler.schedule()
        self._check_plan(plan)
        size = self.config.block_size
        before = dict(self.memory)
        for target, source in plan.copies.items():
            for offset in range(size):
                self.memory[target, offset] = before.get((source, offset), 0)
        for item in plan.items:
            seq = item.seq
            tokens = seq.tokens[: item.start] + item.tokens
            for i in range(len(item.tokens)):
                position = item.start + i
                slot = (seq.blocks[position // size], position % size)
                self.memory[slot] = self.context(seq, tokens, position)
        # Reads happen after all writes, as in one forward pass.
        for item in plan.items:
            tokens = item.seq.tokens[: item.start] + item.tokens
            for position in range(len(tokens)):
                slot = (item.seq.blocks[position // size], position % size)
                expected = self.context(item.seq, tokens, position)
                assert self.memory[slot] == expected, f"wrong KV entry at position {position}"
        for item in plan.items:
            self._sample(item)
        self.scheduler.allocator.check()
        return plan

    def _sample(self, item) -> None:
        self.scheduler.advance(item.seq, len(item.tokens) - item.num_draft)
        if not item.reaches_end:
            return
        draft = item.tokens[len(item.tokens) - item.num_draft :]
        family = [item.seq]
        if item.seq.pending_forks:
            children = self.scheduler.fork(item.seq)
            self.live += children
            family += children
        for seq in family:
            room = seq.request.params.max_tokens - seq.num_output
            accepted = self.rng.randint(0, len(draft))
            new = draft[:accepted] + ([self.rng.randrange(3)] if accepted < room else [])
            seq.tokens += new
            self.scheduler.advance(seq, len(new) - 1)
            if seq.num_output == seq.request.params.max_tokens:
                self.scheduler.finish(seq)
                self.live.remove(seq)
                self.finished.append(seq)

    def _check_plan(self, plan: StepPlan) -> None:
        assert plan.num_tokens <= self.config.max_tokens_per_step
        assert len(self.scheduler.running) <= self.config.max_num_seqs
        writers = [
            (item.seq.blocks[p // self.config.block_size], p % self.config.block_size)
            for item in plan.items
            for p in range(item.start, item.start + len(item.tokens))
        ]
        assert len(writers) == len(set(writers)), "two sequences write the same slot"
        for item in plan.items:
            first = item.start // self.config.block_size
            last = (item.start + len(item.tokens) - 1) // self.config.block_size
            for block in item.seq.blocks[first : last + 1]:
                assert self.scheduler.allocator.is_writable(block)

    def drain(self, limit: int = 5000) -> None:
        for _ in range(limit):
            if not self.live:
                break
            self.step()
        assert not self.live, "some request never finished"
        assert self.scheduler.allocator.num_used == 0, "blocks leaked"
        assert not self.scheduler.running and not self.scheduler.waiting


_ids = count()


def request(prompt: list[int], max_tokens: int = 4, n: int = 1, **kwargs) -> Request:
    params = SamplingParams(max_tokens=max_tokens, n=n)
    return Request(id=str(next(_ids)), prompt=prompt, params=params, **kwargs)


def config(**overrides) -> EngineConfig:
    values = {
        "num_blocks": 16, "block_size": 4, "max_num_seqs": 4,
        "max_tokens_per_step": 16, "max_model_len": 64, **overrides,
    }  # fmt: skip
    return EngineConfig(**values)


# A three-letter alphabet and short prompts make shared prefixes common.
arrivals = st.fixed_dictionaries(
    {
        "prompt": st.lists(st.integers(0, 2), min_size=1, max_size=20),
        "max_tokens": st.integers(1, 12),
        "n": st.integers(1, 3),
        "adapter": st.sampled_from([None, None, "a"]),
    }
)
operations = st.lists(
    st.one_of(
        arrivals,
        st.just("step"),
        st.just("step"),
        st.tuples(st.just("cancel"), st.integers(0, 100)),
    ),
    max_size=40,
)


@hypothesis_settings(max_examples=300)
@given(
    operations=operations,
    seed=st.integers(0, 1000),
    num_blocks=st.integers(8, 20),
    draft=st.integers(0, 3),
    prefix_caching=st.booleans(),
    policy=st.sampled_from(["continuous", "static"]),
)
def test_random_traffic(operations, seed, num_blocks, draft, prefix_caching, policy) -> None:
    """No leak, no double free, no wrong read, and every request that is not cancelled finishes."""
    simulator = Simulator(
        config(
            num_blocks=num_blocks,
            max_draft_tokens=draft,
            prefix_caching=prefix_caching,
            policy=policy,
        ),
        seed,
    )
    for operation in operations:
        if operation == "step":
            simulator.step()
        elif isinstance(operation, tuple):
            if simulator.live:
                simulator.cancel(simulator.live[operation[1] % len(simulator.live)])
        else:
            simulator.add(**operation)
    simulator.drain()


def test_new_request_joins_while_another_is_decoding() -> None:
    simulator = Simulator(config())
    first = simulator.add(prompt=[0, 1, 2], max_tokens=10)
    simulator.step()
    second = simulator.add(prompt=[2, 1, 0], max_tokens=2)
    plan = simulator.step()
    assert {item.seq for item in plan.items} == {first, second}


def test_static_policy_waits_for_the_whole_batch() -> None:
    simulator = Simulator(config(policy="static"))
    first = simulator.add(prompt=[0, 1, 2], max_tokens=4)
    simulator.step()
    late = simulator.add(prompt=[2, 1, 0], max_tokens=1)
    while first in simulator.live:
        assert all(item.seq is not late for item in simulator.step().items)
    assert [item.seq for item in simulator.step().items] == [late]


def test_long_prompt_does_not_stall_decodes() -> None:
    simulator = Simulator(config(num_blocks=32, max_tokens_per_step=8))
    decoding = simulator.add(prompt=[0], max_tokens=20)
    simulator.step()
    long = simulator.add(prompt=[i % 3 for i in range(30)], max_tokens=1)
    chunks = []
    while long in simulator.live:
        plan = simulator.step()
        assert plan.items[0].seq is decoding, "the decode must be in every iteration"
        chunks += [len(item.tokens) for item in plan.items if item.seq is long]
    assert chunks == [7, 7, 7, 7, 2]


def test_shared_prefix_is_computed_once() -> None:
    simulator = Simulator(config())
    prefix = [0, 1, 2, 0, 1, 2, 0, 1]
    simulator.add(prompt=[*prefix, 0], max_tokens=1)
    simulator.step()
    simulator.add(prompt=[*prefix, 1], max_tokens=1)
    (item,) = simulator.step().items
    assert (item.start, item.tokens) == (8, [1])


def test_fully_cached_prompt_copies_the_block_it_must_rewrite() -> None:
    """The last token is always recomputed for its logits, and its block belongs to the cache."""
    simulator = Simulator(config())
    prompt = [0, 1, 2, 0, 1, 2, 0, 1]
    simulator.add(prompt=prompt, max_tokens=1)
    simulator.step()
    simulator.add(prompt=prompt, max_tokens=1)
    plan = simulator.step()
    assert [(item.start, len(item.tokens)) for item in plan.items] == [(7, 1)]
    assert len(plan.copies) == 1


def test_prefix_is_not_shared_between_adapters() -> None:
    simulator = Simulator(config())
    prompt = [0, 1, 2, 0, 1, 2, 0, 1]
    simulator.add(prompt=prompt, max_tokens=1)
    simulator.step()
    simulator.add(prompt=prompt, max_tokens=1, adapter="a")
    (item,) = simulator.step().items
    assert item.start == 0


def test_forks_share_the_prompt_and_copy_only_the_partial_block() -> None:
    simulator = Simulator(config())
    parent = simulator.add(prompt=[0, 1, 2, 0, 1, 2], max_tokens=6, n=3)
    simulator.step()
    allocator = simulator.scheduler.allocator
    assert allocator.num_used == 2
    assert allocator.refcount(parent.blocks[0]) == 3
    plan = simulator.step()
    assert len(plan.copies) == 2  # the last owner keeps the original
    assert allocator.refcount(parent.blocks[0]) == 3


def test_latest_arrival_is_preempted_and_resumes() -> None:
    simulator = Simulator(config(num_blocks=6, prefix_caching=False, watermark=0.0))
    old = simulator.add(prompt=[0] * 8, max_tokens=12)
    new = simulator.add(prompt=[1] * 8, max_tokens=12)
    simulator.drain()
    assert old.num_preemptions == 0
    assert new.num_preemptions > 0
    assert simulator.finished == [old, new]


def test_impossible_and_excess_requests_are_refused() -> None:
    scheduler = Scheduler(config(max_waiting=1))
    with pytest.raises(RequestTooLong):
        scheduler.add(request([0] * 60, max_tokens=5))
    with pytest.raises(RequestTooLong):
        scheduler.add(request([0], n=5))
    scheduler.add(request([0]))
    with pytest.raises(QueueFull):
        scheduler.add(request([0]))


def test_simulator_detects_missing_copy_on_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guards the test harness itself: break the rule and the property test must notice."""
    monkeypatch.setattr(BlockAllocator, "is_writable", lambda self, block: True)
    monkeypatch.setattr(Simulator, "_check_plan", lambda self, plan: None)
    simulator = Simulator(config())
    simulator.add(prompt=[0, 1, 2, 0, 1, 2], max_tokens=6, n=3)
    with pytest.raises(AssertionError, match="wrong KV entry"):
        simulator.drain()
