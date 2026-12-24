from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from interleave.blocks import chain_hash, root_hash

if TYPE_CHECKING:
    from interleave.constrain.grammar import TokenGrammar
    from interleave.tokenizer import TextStream


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"
    ERROR = "error"


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()
    ignore_eos: bool = False
    n: int = 1
    grammar: TokenGrammar | None = None

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.n < 1:
            raise ValueError("n must be at least 1")
        if any(not s for s in self.stop):
            raise ValueError("stop strings must not be empty")


@dataclass(eq=False)
class Request:
    id: str
    prompt: list[int]
    params: SamplingParams
    adapter: str | None = None
    cache_salt: str | None = None
    arrival: float = field(default_factory=time.perf_counter)
    # Set by the scheduler; defines first-come-first-served order.
    order: int = -1
    seed: int = 0
    unfinished: int = 0
    cached_tokens: int = 0
    first_scheduled: float | None = None

    def __post_init__(self) -> None:
        if not self.prompt:
            raise ValueError("prompt must contain at least one token")
        self.seed = random.getrandbits(48) if self.params.seed is None else self.params.seed
        self.unfinished = self.params.n


class Sequence:
    """One output stream of a request, and the KV blocks that back it.

    `tokens` is prompt plus output. The first `num_computed` of them have valid KV entries. A
    sequence is decoding when exactly one token is left to compute, and prefilling when more are.
    A preempted sequence is simply one whose `num_computed` went back to zero, so it needs no
    special path: its earlier output is recomputed as if it were part of the prompt.
    """

    def __init__(self, request: Request, index: int = 0) -> None:
        self.request = request
        self.index = index
        self.tokens = list(request.prompt)
        self.num_computed = 0
        self.blocks: list[int] = []
        self.finish_reason: FinishReason | None = None
        self.running = False
        # Outputs that will be split off this sequence once the shared prompt is computed.
        self.pending_forks = request.params.n - 1
        self.grammar_state = request.params.grammar.start if request.params.grammar else 0
        self.stream: TextStream | None = None
        self.last_token_time: float | None = None
        self.num_preemptions = 0
        self._digests: list[bytes] = []

    @property
    def num_output(self) -> int:
        return len(self.tokens) - len(self.request.prompt)

    @property
    def remaining(self) -> int:
        return len(self.tokens) - self.num_computed

    @property
    def sort_key(self) -> tuple[int, int]:
        return (self.request.order, self.index)

    def digests(self, count: int, block_size: int) -> list[bytes]:
        """Chained hashes of the first `count` full blocks of this sequence."""
        while len(self._digests) < count:
            i = len(self._digests)
            parent = (
                self._digests[-1] if i else root_hash(self.request.adapter, self.request.cache_salt)
            )
            tokens = self.tokens[i * block_size : (i + 1) * block_size]
            self._digests.append(chain_hash(parent, tokens))
        return self._digests[:count]

    def fork(self, index: int) -> Sequence:
        child = Sequence(self.request, index)
        child.tokens = list(self.tokens)
        child.num_computed = self.num_computed
        child.blocks = list(self.blocks)
        child.pending_forks = 0
        child._digests = list(self._digests)
        return child
