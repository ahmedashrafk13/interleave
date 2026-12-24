from __future__ import annotations

import json
import random
import re

import jsonschema
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from interleave.constrain import GrammarError, TokenGrammar, TokenTable, schema_to_regex
from interleave.constrain.regex import Dfa, compile_regex, utf8_sequences

# Random patterns over a small alphabet, compared with Python's own engine.
atoms = st.sampled_from(["a", "b", "é", ".", "[ab]", "[^a]", "[a-c]", r"\d", r"\W", r"\.", "[^é]"])
patterns = st.recursive(
    atoms,
    lambda inner: st.one_of(
        st.lists(inner, min_size=1, max_size=3).map("".join),
        st.lists(inner, min_size=2, max_size=3).map(lambda xs: f"(?:{'|'.join(xs)})"),
        st.tuples(inner, st.sampled_from(["*", "+", "?", "{2}", "{1,2}", "{,}", "{1,}"])).map(
            lambda t: f"(?:{t[0]}){t[1].replace('{,}', '{0,}')}"
        ),
    ),
    max_leaves=6,
)


@settings(max_examples=400)
@given(pattern=patterns, text=st.text(alphabet="abc1é.€😀\n", max_size=6))
def test_agrees_with_python_re(pattern: str, text: str) -> None:
    expected = re.fullmatch(pattern, text, re.ASCII) is not None
    assert compile_regex(pattern).matches(text) == expected


@settings(max_examples=100)
@given(pattern=patterns)
def test_every_live_state_can_reach_a_match(pattern: str) -> None:
    dfa = compile_regex(pattern)
    alive = dfa.accepting.copy()
    for _ in range(len(alive)):
        alive |= alive[dfa.table].any(1)
    assert alive[1:].all() and not alive[0]


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(0, 0x10FFFF), (0x7F, 0x80), (0x7FF, 0x800), (0xD700, 0xE001), (0xFFFF, 0x10000), (0xE9, 0xE9),
     (0x100, 0x20AC), (0x12345, 0x54321)],
)  # fmt: skip
def test_utf8_ranges_cover_exactly_the_code_points(lo: int, hi: int) -> None:
    sequences = utf8_sequences(lo, hi)
    total = sum(int(np.prod([b - a + 1 for a, b in seq])) for seq in sequences)
    surrogates = max(0, min(hi, 0xDFFF) - max(lo, 0xD800) + 1)
    assert total == hi - lo + 1 - surrogates
    for code in {lo, hi, (lo + hi) // 2, lo + 1, hi - 1, 0xD7FF, 0xE000}:
        if 0xD800 <= code <= 0xDFFF:
            continue
        data = chr(code).encode()
        hits = [
            len(seq) == len(data) and all(a <= x <= b for x, (a, b) in zip(data, seq, strict=True))
            for seq in sequences
            if len(seq) == len(data)
        ]
        assert sum(hits) == (lo <= code <= hi)


@pytest.mark.parametrize(
    "pattern",
    [
        "(",
        "a)",
        "[a",
        "a{2,1}",
        "a{9999}",
        "a*?",
        "(?=a)",
        r"\b",
        r"\1",
        "*a",
        "[]",
        r"[^\s\S]",
        "(?P<x>a)",
    ],
)
def test_unsupported_patterns_are_refused(pattern: str) -> None:
    with pytest.raises(GrammarError):
        compile_regex(pattern)


def test_state_explosion_is_refused() -> None:
    with pytest.raises(GrammarError, match="states"):
        compile_regex("(?:a|b)*a(?:a|b){14}")


def walk(dfa: Dfa, rng: random.Random, limit: int = 400) -> str | None:
    """A random string the DFA accepts, or None if the walk ran too long."""
    state, out = dfa.start, bytearray()
    while len(out) < limit:
        options = np.flatnonzero(dfa.table[state])
        if dfa.accepting[state] and (len(options) == 0 or rng.random() < 0.2):
            return out.decode()
        if len(options) == 0:
            return None
        # Prefer structure over filler so that strings end and arrays close.
        likely = [b for b in options if chr(b) in '"]},:0123456789']
        byte = rng.choice(likely) if likely and rng.random() < 0.5 else rng.choice(list(options))
        out.append(byte)
        state = int(dfa.table[state, byte])
    return None


SCHEMAS = {
    "person": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 8},
            "age": {"type": "integer"},
            "email": {"anyOf": [{"type": "string", "maxLength": 5}, {"type": "null"}]},
        },
        "required": ["name", "age", "email"],
        "additionalProperties": False,
    },
    "optional fields": {
        "type": "object",
        "properties": {
            "a": {"type": "boolean"},
            "b": {"type": "null"},
            "c": {"type": "number"},
            "d": {"enum": ["x", 'quo"te', 3]},
        },
        "required": ["c"],
    },
    "all optional": {
        "type": "object",
        "properties": {k: {"type": "boolean"} for k in "abc"},
    },
    "arrays and refs": {
        "$defs": {
            "point": {
                "type": "object",
                "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                "required": ["x", "y"],
            }
        },
        "type": "array",
        "items": {"$ref": "#/$defs/point"},
        "minItems": 1,
        "maxItems": 3,
    },
    "possibly empty array": {"type": "array", "items": {"const": "é"}, "maxItems": 2},
    "patterns that could break out of the string": {
        "type": "object",
        "properties": {
            "any": {"type": "string", "pattern": "^.{0,6}$"},
            "not a": {"type": "string", "pattern": "[^a]{1,4}|\\W😀?"},
        },
        "required": ["any", "not a"],
    },
    "type list": {"type": ["boolean", "null"]},
}


@pytest.mark.parametrize("name", SCHEMAS)
def test_every_generated_string_satisfies_the_schema(name: str) -> None:
    schema = SCHEMAS[name]
    dfa = compile_regex(schema_to_regex(schema))
    rng = random.Random(0)
    texts = [t for t in (walk(dfa, rng) for _ in range(300)) if t is not None]
    assert len(set(texts)) > 1
    for text in texts:
        jsonschema.validate(json.loads(text), schema)


@settings(max_examples=100)
@given(st.fixed_dictionaries({}, optional={k: st.booleans() for k in "abc"}))
def test_every_subset_of_optional_fields_is_accepted(value: dict[str, bool]) -> None:
    dfa = compile_regex(schema_to_regex(SCHEMAS["all optional"]))
    ordered = {k: value[k] for k in sorted(value)}
    assert dfa.matches(json.dumps(ordered))
    assert dfa.matches(json.dumps(ordered, separators=(",", ":")))


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "integer", "minimum": 3},
        {"type": "object", "properties": {}, "additionalProperties": {"type": "string"}},
        {"type": "array"},
        {"type": "tuple"},
        {"$ref": "#/$defs/missing"},
        {"$defs": {"n": {"type": "array", "items": {"$ref": "#/$defs/n"}}}, "$ref": "#/$defs/n"},
        {"enum": []},
        {"type": "string", "pattern": 'a"b'},
        {},
    ],
)
def test_schemas_that_cannot_be_honoured_are_refused(schema: dict) -> None:
    with pytest.raises(GrammarError):
        schema_to_regex(schema)


@settings(max_examples=60)
@given(
    vocab=st.lists(st.binary(max_size=4), min_size=1, max_size=30),
    pattern=st.sampled_from(["[a-z]+", ".*", "(?:ab|é)+c?", r"\d{2,4}"]),
    prefix=st.text(alphabet="abé19", max_size=3),
)
def test_mask_matches_checking_each_token(vocab, pattern, prefix) -> None:
    vocab = [*vocab, b"a", b"1", "é".encode(), b""]
    eos = len(vocab) - 1
    grammar = TokenGrammar(pattern, TokenTable(vocab, len(vocab) + 3, (eos,)))
    state = grammar.dfa.run(prefix.encode())
    assume(state != 0)
    mask = grammar.mask(state)
    for token, data in enumerate(vocab[:-1]):
        assert mask[token] == (bool(data) and grammar.dfa.run(data, state) != 0)
        if data:
            assert mask[token] == (grammar.advance(state, token) != 0)
    assert mask[eos] == grammar.dfa.accepting[state]
    assert not mask[eos + 1 :].any()
