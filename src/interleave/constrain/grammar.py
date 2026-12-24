"""Turn a byte-level DFA into a mask over the model's vocabulary.

For a DFA state, a token is allowed if feeding all of its bytes does not reach the dead state.
Checking the vocabulary of Qwen2.5 (about 150k tokens) one token at a time is slow in Python, so
the vocabulary is stored as a trie and walked one level at a time with numpy: all first bytes, then
all second bytes, and so on. Masks are built when a state is first visited and then cached.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from interleave.constrain.errors import GrammarError
from interleave.constrain.regex import Dfa, compile_regex

MAX_CACHED_MASKS = 2048


class TokenTable:
    """The byte strings of all tokens as a trie, one pair of arrays per level.

    Tokens share prefixes, so the trie of Qwen2.5 has about a third as many nodes as the tokens
    have bytes.
    """

    def __init__(self, token_bytes: list[bytes], vocab_size: int, eos_ids: tuple[int, ...]) -> None:
        if vocab_size < len(token_bytes):
            raise ValueError("the tokenizer has more tokens than the model has logits")
        self.token_bytes = token_bytes
        self.vocab_size = vocab_size
        self.eos_ids = eos_ids
        # Special tokens have no text and may never appear inside constrained output.
        active = [(token, 0) for token, data in enumerate(token_bytes) if data]
        self.levels: list[tuple[np.ndarray, np.ndarray]] = []  # (parent node, byte) per node
        self.ends: list[tuple[np.ndarray, np.ndarray]] = []  # (token, node) for tokens ending here
        while active:
            depth = len(self.levels)
            nodes: dict[int, int] = {}
            following: list[tuple[int, int]] = []
            ends: list[tuple[int, int]] = []
            for token, parent in active:
                data = token_bytes[token]
                node = nodes.setdefault(parent * 256 + data[depth], len(nodes))
                (ends if len(data) == depth + 1 else following).append((token, node))
            keys = np.fromiter(nodes, dtype=np.int64, count=len(nodes))
            self.levels.append((keys // 256, keys % 256))
            pairs = np.array(ends, dtype=np.int64).reshape(-1, 2)
            self.ends.append((pairs[:, 0], pairs[:, 1]))
            active = following

    def allowed(self, dfa: Dfa, state: int) -> np.ndarray:
        flat = dfa.table.reshape(-1)
        states = np.array([state], dtype=np.int32)
        mask = np.zeros(self.vocab_size, dtype=bool)
        for (parents, data), (tokens, nodes) in zip(self.levels, self.ends, strict=True):
            states = flat[states[parents] * 256 + data]
            mask[tokens] = states[nodes] != 0
            if not states.any():
                break
        if dfa.accepting[state]:
            mask[list(self.eos_ids)] = True
        return mask


class TokenGrammar:
    def __init__(self, pattern: str, table: TokenTable) -> None:
        self.pattern = pattern
        self.dfa = compile_regex(pattern)
        self.table = table
        self.start = self.dfa.start
        self._masks: dict[int, np.ndarray] = {}
        self._lock = threading.Lock()
        if not self.mask(self.start).any():
            raise GrammarError("no token can start this pattern")

    def mask(self, state: int) -> np.ndarray:
        """Boolean mask over the model's logits. Stored as bits: 19 KB instead of 150 KB."""
        with self._lock:
            packed = self._masks.get(state)
            if packed is None:
                if len(self._masks) >= MAX_CACHED_MASKS:
                    self._masks.pop(next(iter(self._masks)))
                packed = np.packbits(self.table.allowed(self.dfa, state))
                self._masks[state] = packed
        return np.unpackbits(packed, count=self.table.vocab_size).view(bool)

    def advance(self, state: int, token: int) -> int:
        """State after `token`; 0 means the token was not allowed."""
        if token >= len(self.table.token_bytes) or not self.table.token_bytes[token]:
            return 0
        return self.dfa.run(self.table.token_bytes[token], state)


class GrammarCompiler:
    """Compiles patterns for one vocabulary and remembers the most recent ones."""

    def __init__(self, table: TokenTable, cache_size: int = 32) -> None:
        self._compile = lru_cache(maxsize=cache_size)(lambda p: TokenGrammar(p, table))

    def compile(self, pattern: str) -> TokenGrammar:
        return self._compile(pattern)
