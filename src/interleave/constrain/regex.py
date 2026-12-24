"""A regular expression compiler that targets bytes.

pattern -> syntax tree -> NFA -> DFA. The DFA works on UTF-8 bytes, not characters, because a
language model token can end in the middle of a multi-byte character.

Supported: literals, `.`, classes, escapes (\\d \\w \\s and their complements, ASCII meaning),
groups, alternation, and the greedy quantifiers * + ? {m} {m,} {m,n}. The pattern must match the
whole output. Lookaround, backreferences and lazy quantifiers are rejected.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from interleave.constrain.errors import GrammarError

MAX_CODEPOINT = 0x10FFFF
MAX_REPEAT = 512
MAX_NFA_STATES = 60_000
MAX_DFA_STATES = 8_000

Ranges = list[tuple[int, int]]

DIGIT: Ranges = [(48, 57)]
WORD: Ranges = [(48, 57), (65, 90), (95, 95), (97, 122)]
SPACE: Ranges = [(9, 13), (32, 32)]
_CONTROL = {"n": 10, "t": 9, "r": 13, "f": 12, "v": 11, "0": 0}


@dataclass(frozen=True)
class Chars:
    ranges: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Concat:
    parts: tuple[Node, ...]


@dataclass(frozen=True)
class Union:
    options: tuple[Node, ...]


@dataclass(frozen=True)
class Repeat:
    item: Node
    low: int
    high: int | None


Node = Chars | Concat | Union | Repeat


def negate(ranges: Ranges) -> Ranges:
    out, at = [], 0
    for lo, hi in sorted(ranges):
        if lo > at:
            out.append((at, lo - 1))
        at = max(at, hi + 1)
    if at <= MAX_CODEPOINT:
        out.append((at, MAX_CODEPOINT))
    return out


class _Parser:
    def __init__(self, pattern: str) -> None:
        self.text = pattern
        self.at = 0

    def fail(self, message: str) -> GrammarError:
        return GrammarError(f"regex: {message} at position {self.at}")

    def peek(self) -> str:
        return self.text[self.at] if self.at < len(self.text) else ""

    def take(self) -> str:
        if self.at >= len(self.text):
            raise self.fail("unexpected end of pattern")
        self.at += 1
        return self.text[self.at - 1]

    def parse(self) -> Node:
        if self.peek() == "^":
            self.at += 1
        node = self.union()
        if self.at < len(self.text):
            raise self.fail("unbalanced ')'")
        return node

    def union(self) -> Node:
        options = [self.concat()]
        while self.peek() == "|":
            self.at += 1
            options.append(self.concat())
        return options[0] if len(options) == 1 else Union(tuple(options))

    def concat(self) -> Node:
        parts: list[Node] = []
        while self.peek() not in ("", "|", ")"):
            if self.peek() == "$" and self.at == len(self.text) - 1:
                self.at += 1
                break
            parts.append(self.repeat())
        return parts[0] if len(parts) == 1 else Concat(tuple(parts))

    def repeat(self) -> Node:
        node = self.atom()
        while self.peek() in ("*", "+", "?", "{") and self.peek():
            op = self.take()
            if op == "{":
                low, high = self.bounds()
            else:
                low, high = {"*": (0, None), "+": (1, None), "?": (0, 1)}[op]
            node = Repeat(node, low, high)
            if self.peek() in ("?", "+") and self.peek():
                raise self.fail("lazy and possessive quantifiers are not supported")
        return node

    def bounds(self) -> tuple[int, int | None]:
        end = self.text.find("}", self.at)
        body = self.text[self.at : end] if end >= 0 else ""
        low, comma, high = body.partition(",")
        if not low.isdigit() or (high and not high.isdigit()):
            raise self.fail("malformed {m,n}")
        self.at = end + 1
        lo = int(low)
        hi = int(high) if high else (None if comma else lo)
        if lo > MAX_REPEAT or (hi is not None and (hi > MAX_REPEAT or hi < lo)):
            raise self.fail(f"repeat bounds must be ordered and at most {MAX_REPEAT}")
        return lo, hi

    def atom(self) -> Node:
        ch = self.take()
        if ch == "(":
            if self.peek() == "?":
                self.at += 1
                if self.take() != ":":
                    raise self.fail("only (?:...) groups are supported")
            node = self.union()
            if self.peek() != ")":
                raise self.fail("missing ')'")
            self.at += 1
            return node
        if ch == "[":
            return Chars(tuple(self.char_class()))
        if ch == ".":
            return Chars(tuple(negate([(10, 10)])))
        if ch == "\\":
            return Chars(tuple(self.escape()))
        if ch in "*+?{^$":
            raise self.fail(f"unexpected {ch!r}")
        return Chars(((ord(ch), ord(ch)),))

    def escape(self) -> Ranges:
        ch = self.take()
        shorthand = {"d": DIGIT, "w": WORD, "s": SPACE}.get(ch.lower())
        if shorthand is not None:
            return negate(shorthand) if ch.isupper() else shorthand
        if ch in _CONTROL:
            code = _CONTROL[ch]
        elif ch in "xu":
            digits = self.text[self.at : self.at + (2 if ch == "x" else 4)]
            try:
                code = int(digits, 16)
            except ValueError:
                raise self.fail("malformed hex escape") from None
            self.at += len(digits)
        elif ch.isalnum():
            raise self.fail(f"unsupported escape \\{ch}")
        else:
            code = ord(ch)
        return [(code, code)]

    def char_class(self) -> Ranges:
        inverted = self.peek() == "^"
        if inverted:
            self.at += 1
        out: Ranges = []
        first = True
        while first or self.peek() != "]":
            first = False
            ch = self.take()
            item = self.escape() if ch == "\\" else [(ord(ch), ord(ch))]
            if self.peek() == "-" and self.text[self.at + 1 : self.at + 2] not in ("]", ""):
                self.at += 1
                ch = self.take()
                upper = self.escape() if ch == "\\" else [(ord(ch), ord(ch))]
                lo, hi = item[0][0], upper[0][1]
                if len(item) != 1 or len(upper) != 1 or hi < lo:
                    raise self.fail("malformed character range")
                item = [(lo, hi)]
            out.extend(item)
        self.at += 1
        return negate(out) if inverted else sorted(out)


def without_characters(pattern: str, excluded: Ranges) -> str:
    """Rewrite a pattern so that no match contains any of the excluded characters."""
    return _to_text(_restrict(_Parser(pattern).parse(), negate(excluded)))


def _restrict(node: Node, allowed: Ranges) -> Node:
    if isinstance(node, Chars):
        ranges = [
            (max(a, lo), min(b, hi))
            for a, b in node.ranges
            for lo, hi in allowed
            if max(a, lo) <= min(b, hi)
        ]
        if not ranges:
            raise GrammarError("pattern requires a character that is not allowed here")
        return Chars(tuple(ranges))
    if isinstance(node, Concat):
        return Concat(tuple(_restrict(part, allowed) for part in node.parts))
    if isinstance(node, Union):
        return Union(tuple(_restrict(option, allowed) for option in node.options))
    return Repeat(_restrict(node.item, allowed), node.low, node.high)


def _to_text(node: Node) -> str:
    if isinstance(node, Chars):
        return "[" + "".join(f"{_quote(lo)}-{_quote(hi)}" for lo, hi in node.ranges) + "]"
    if isinstance(node, Concat):
        return "(?:" + "".join(map(_to_text, node.parts)) + ")"
    if isinstance(node, Union):
        return "(?:" + "|".join(map(_to_text, node.options)) + ")"
    return f"(?:{_to_text(node.item)}){{{node.low},{'' if node.high is None else node.high}}}"


def _quote(code: int) -> str:
    return f"\\u{code:04x}" if code <= 0xFFFF else chr(code)


def utf8_sequences(lo: int, hi: int) -> list[list[tuple[int, int]]]:
    """Cover the code points lo..hi with sequences of byte ranges.

    For example U+0080..U+07FF becomes [(0xC2, 0xDF), (0x80, 0xBF)]. Surrogates have no UTF-8
    encoding and are skipped.
    """
    if lo > hi:
        return []
    if lo <= 0xDFFF and hi >= 0xD800:
        return utf8_sequences(lo, 0xD7FF) + utf8_sequences(0xE000, hi)
    for limit in (0x7F, 0x7FF, 0xFFFF):
        if lo <= limit < hi:
            return utf8_sequences(lo, limit) + utf8_sequences(limit + 1, hi)
    if hi <= 0x7F:
        return [[(lo, hi)]]
    # Split until all continuation bytes after the first differing one span their full range.
    for i in range(1, len(chr(hi).encode())):
        low_bits = (1 << (6 * i)) - 1
        if lo & ~low_bits != hi & ~low_bits:
            if lo & low_bits:
                return utf8_sequences(lo, lo | low_bits) + utf8_sequences((lo | low_bits) + 1, hi)
            if hi & low_bits != low_bits:
                cut = hi & ~low_bits
                return utf8_sequences(lo, cut - 1) + utf8_sequences(cut, hi)
    return [list(zip(chr(lo).encode(), chr(hi).encode(), strict=True))]


class _Nfa:
    def __init__(self) -> None:
        self.eps: list[list[int]] = []
        self.edges: list[list[tuple[int, int, int]]] = []

    def state(self) -> int:
        if len(self.eps) >= MAX_NFA_STATES:
            raise GrammarError("pattern is too large")
        self.eps.append([])
        self.edges.append([])
        return len(self.eps) - 1

    def build(self, node: Node, start: int) -> int:
        """Add `node` after state `start` and return the state reached once it has matched."""
        if isinstance(node, Chars):
            end = self.state()
            sequences = [s for lo, hi in node.ranges for s in utf8_sequences(lo, hi)]
            if not sequences:
                raise GrammarError("a character class matches nothing")
            for sequence in sequences:
                at = start
                for i, (a, b) in enumerate(sequence):
                    to = end if i == len(sequence) - 1 else self.state()
                    self.edges[at].append((a, b, to))
                    at = to
            return end
        if isinstance(node, Concat):
            for part in node.parts:
                start = self.build(part, start)
            return start
        if isinstance(node, Union):
            end = self.state()
            for option in node.options:
                branch = self.state()
                self.eps[start].append(branch)
                self.eps[self.build(option, branch)].append(end)
            return end
        for _ in range(node.low):
            start = self.build(node.item, start)
        end = self.state()
        if node.high is None:
            loop = self.state()
            self.eps[start].append(loop)
            self.eps[loop].append(end)
            self.eps[self.build(node.item, loop)].append(loop)
            return end
        for _ in range(node.high - node.low):
            self.eps[start].append(end)
            start = self.build(node.item, start)
        self.eps[start].append(end)
        return end

    def closure(self, states: Collection[int]) -> frozenset[int]:
        seen, stack = set(states), list(states)
        while stack:
            for to in self.eps[stack.pop()]:
                if to not in seen:
                    seen.add(to)
                    stack.append(to)
        return frozenset(seen)


@dataclass(frozen=True)
class Dfa:
    """`table[state, byte]` is the next state. State 0 is dead: nothing can match from there.

    Every other state can still reach a match. That holds by construction, because no part of a
    pattern is allowed to match nothing at all, and it is what lets a mask promise that the output
    so far can be completed.
    """

    table: np.ndarray
    accepting: np.ndarray
    start: int

    def run(self, data: bytes, state: int | None = None) -> int:
        at = self.start if state is None else state
        for byte in data:
            at = int(self.table[at, byte])
        return at

    def matches(self, text: str) -> bool:
        return bool(self.accepting[self.run(text.encode())])


def compile_regex(pattern: str) -> Dfa:
    try:
        tree = _Parser(pattern).parse()
        nfa = _Nfa()
        start = nfa.state()
        end = nfa.build(tree, start)
    except RecursionError:
        raise GrammarError("pattern is nested too deeply") from None

    first = nfa.closure({start})
    ids: dict[frozenset[int], int] = {frozenset(): 0, first: 1}
    rows = [np.zeros(256, dtype=np.int32)]
    accepting = [False]
    queue = [first]
    closures: dict[frozenset[int], frozenset[int]] = {}
    for current in queue:  # grows while we iterate
        accepting.append(end in current)
        row = np.zeros(256, dtype=np.int32)
        edges = [edge for state in current for edge in nfa.edges[state]]
        # Within a segment between two range boundaries every byte behaves the same.
        cuts = sorted({lo for lo, _, _ in edges} | {hi + 1 for _, hi, _ in edges})
        for lo, stop in itertools.pairwise(cuts):
            targets = frozenset(to for a, b, to in edges if a <= lo <= b)
            if not targets:
                continue
            closed = closures.get(targets) or closures.setdefault(targets, nfa.closure(targets))
            if closed not in ids:
                if len(ids) >= MAX_DFA_STATES:
                    raise GrammarError(f"pattern needs more than {MAX_DFA_STATES} states")
                ids[closed] = len(ids)
                queue.append(closed)
            row[lo:stop] = ids[closed]
        rows.append(row)

    return Dfa(np.stack(rows), np.array(accepting), start=1)
