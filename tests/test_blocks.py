from __future__ import annotations

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from interleave.blocks import BlockAllocator, OutOfBlocks, chain_hash, root_hash

NUM_BLOCKS = 6


class AllocatorMachine(RuleBasedStateMachine):
    """Random owners take, share, publish and drop blocks; a plain list of owners is the model."""

    def __init__(self) -> None:
        super().__init__()
        self.allocator = BlockAllocator(NUM_BLOCKS)
        self.owners: list[list[int]] = []
        self.published: dict[bytes, int] = {}

    def references(self, block: int) -> int:
        return sum(owner.count(block) for owner in self.owners)

    @rule(n=st.integers(1, 4))
    def allocate(self, n: int) -> None:
        free = [b for b in range(NUM_BLOCKS) if not self.references(b)]
        if n > len(free):
            with pytest.raises(OutOfBlocks):
                self.allocator.allocate(n)
            return
        got = self.allocator.allocate(n)
        assert len(set(got)) == n and set(got) <= set(free)
        self.published = {d: b for d, b in self.published.items() if b not in got}
        self.owners.append(got)

    @precondition(lambda self: self.owners)
    @rule(data=st.data())
    def fork(self, data: st.DataObject) -> None:
        owner = data.draw(st.sampled_from(self.owners))
        self.allocator.share(owner)
        self.owners.append(list(owner))

    @precondition(lambda self: self.owners)
    @rule(data=st.data())
    def release(self, data: st.DataObject) -> None:
        index = data.draw(st.integers(0, len(self.owners) - 1))
        self.allocator.release(self.owners.pop(index))

    @precondition(lambda self: self.owners)
    @rule(data=st.data(), key=st.integers(0, 5))
    def publish(self, data: st.DataObject, key: int) -> None:
        block = data.draw(st.sampled_from(data.draw(st.sampled_from(self.owners))))
        digest = chain_hash(b"", [key])
        self.allocator.publish(block, digest)
        if digest not in self.published and block not in self.published.values():
            self.published[digest] = block

    @rule(key=st.integers(0, 5))
    def revive(self, key: int) -> None:
        digest = chain_hash(b"", [key])
        found = self.allocator.lookup([digest])
        assert found == ([self.published[digest]] if digest in self.published else [])
        if found:
            self.allocator.share(found)
            self.owners.append(found)

    @invariant()
    def agrees_with_model(self) -> None:
        self.allocator.check()
        used = 0
        for block in range(NUM_BLOCKS):
            refs = self.references(block)
            used += refs > 0
            assert self.allocator.refcount(block) == refs
            sole = refs == 1 and block not in self.published.values()
            assert self.allocator.is_writable(block) == sole
        assert self.allocator.num_used == used
        assert self.allocator.num_free == NUM_BLOCKS - used

    def teardown(self) -> None:
        for owner in self.owners:
            self.allocator.release(owner)
        assert self.allocator.num_free == NUM_BLOCKS


AllocatorMachine.TestCase.settings = settings(max_examples=150, stateful_step_count=40)
TestAllocator = AllocatorMachine.TestCase


def test_double_free_is_detected() -> None:
    allocator = BlockAllocator(2)
    blocks = allocator.allocate(1)
    allocator.release(blocks)
    with pytest.raises(ValueError, match="double free"):
        allocator.release(blocks)


def test_free_block_without_prefix_cannot_be_shared() -> None:
    with pytest.raises(ValueError, match="holds no cached prefix"):
        BlockAllocator(2).share([0])


def test_uncached_blocks_are_reused_before_cached_ones_are_evicted() -> None:
    allocator = BlockAllocator(3)
    head, tail, scratch = allocator.allocate(3)
    allocator.publish(head, b"head")
    allocator.publish(tail, b"tail")
    allocator.release([head, tail, scratch])
    assert allocator.allocate(1) == [scratch]
    # Of the cached ones, the end of the sequence goes first.
    assert allocator.allocate(1) == [tail]
    assert allocator.lookup([b"head"]) == [head]


def test_prefix_identity_covers_history_adapter_and_salt() -> None:
    assert chain_hash(b"a", [1, 2]) != chain_hash(b"b", [1, 2])
    roots = {root_hash(None, None), root_hash("x", None), root_hash(None, "x"), root_hash("x", "x")}
    assert len(roots) == 4
