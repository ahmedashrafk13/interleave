"""Bookkeeping for the paged KV cache: which block belongs to whom.

This module never touches tensors. It hands out block ids, counts references, and remembers which
free blocks still hold a reusable prefix. The tensors live in `kv_cache.py`.

A block is always in exactly one of two states:

* in use: refcount >= 1, not in the free list
* free: refcount == 0, in the free list, possibly still registered in the prefix map

Free blocks that hold a cached prefix are only forgotten when they are handed out again, so the
free list doubles as an LRU cache.
"""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict
from collections.abc import Iterable, Sequence

ROOT = b""


class OutOfBlocks(Exception):
    pass


def chain_hash(parent: bytes, tokens: Sequence[int]) -> bytes:
    """Identify a block by its own tokens and everything before it.

    A cryptographic hash is used because a collision would silently serve one user another
    user's context.
    """
    return hashlib.sha256(parent + array("q", tokens).tobytes()).digest()


def root_hash(adapter: str | None, salt: str | None) -> bytes:
    """Seed for the first block. KV computed under one adapter is wrong for another."""
    if adapter is None and salt is None:
        return ROOT
    return hashlib.sha256(repr((adapter, salt)).encode()).digest()


class BlockAllocator:
    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self._refs = [0] * num_blocks
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))
        self._by_hash: dict[bytes, int] = {}
        self._hash_of: dict[int, bytes] = {}

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def num_cached(self) -> int:
        return len(self._by_hash)

    def refcount(self, block: int) -> int:
        return self._refs[block]

    def allocate(self, n: int = 1) -> list[int]:
        """Take `n` blocks, evicting the least recently used cached prefixes if needed."""
        if n > len(self._free):
            raise OutOfBlocks(f"need {n} blocks, {len(self._free)} free")
        out = []
        for _ in range(n):
            block, _ = self._free.popitem(last=False)
            self._forget(block)
            self._refs[block] = 1
            out.append(block)
        return out

    def share(self, blocks: Iterable[int]) -> None:
        """Add a reference to blocks that are in use, or revive cached ones from the free list."""
        for block in blocks:
            if self._refs[block] == 0:
                if block not in self._hash_of:
                    raise ValueError(f"block {block} is free and holds no cached prefix")
                del self._free[block]
            self._refs[block] += 1

    def release(self, blocks: Sequence[int]) -> None:
        """Drop one reference per block.

        Blocks are released last to first, so that the tail of a sequence, which is the least
        likely part to be shared, is evicted before its head.
        """
        for block in reversed(blocks):
            if self._refs[block] == 0:
                raise ValueError(f"double free of block {block}")
            self._refs[block] -= 1
            if self._refs[block] == 0:
                self._free[block] = None
                if block not in self._hash_of:
                    # Nothing to reuse, so hand it out before evicting any cached prefix.
                    self._free.move_to_end(block, last=False)

    def is_writable(self, block: int) -> bool:
        """A block may be written in place only by its sole owner and before it is published."""
        return self._refs[block] == 1 and block not in self._hash_of

    def publish(self, block: int, digest: bytes) -> None:
        """Make a full, computed block available to later requests with the same prefix.

        If another block already holds this prefix the first one stays canonical; the duplicate
        is private to its owner and is dropped when that owner finishes.
        """
        if self._refs[block] == 0:
            raise ValueError(f"cannot publish free block {block}")
        if digest in self._by_hash or block in self._hash_of:
            return
        self._by_hash[digest] = block
        self._hash_of[block] = digest

    def lookup(self, digests: Iterable[bytes]) -> list[int]:
        """Return the blocks for the longest cached prefix of `digests`, without claiming them."""
        out = []
        for digest in digests:
            block = self._by_hash.get(digest)
            if block is None:
                break
            out.append(block)
        return out

    def is_idle(self, block: int) -> bool:
        return self._refs[block] == 0

    def clear_cache(self) -> None:
        self._by_hash.clear()
        self._hash_of.clear()

    def _forget(self, block: int) -> None:
        digest = self._hash_of.pop(block, None)
        if digest is not None:
            del self._by_hash[digest]

    def check(self) -> None:
        """Raise if any invariant is broken. Used by the tests after every operation."""
        for block, refs in enumerate(self._refs):
            if refs < 0:
                raise AssertionError(f"negative refcount on block {block}")
            if (refs == 0) != (block in self._free):
                raise AssertionError(f"block {block} has refcount {refs} but wrong free state")
        if len(self._by_hash) != len(self._hash_of):
            raise AssertionError("prefix map and its inverse disagree")
        for digest, block in self._by_hash.items():
            if self._hash_of.get(block) != digest:
                raise AssertionError(f"prefix map entry for block {block} has no inverse")
