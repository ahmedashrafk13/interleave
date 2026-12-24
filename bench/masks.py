"""Cost of constrained decoding on the CPU: compiling a pattern and building token masks."""

from __future__ import annotations

import statistics
import time

from common import MODEL, environment, save
from interleave.config import ModelConfig
from interleave.constrain import TokenGrammar, TokenTable, schema_to_regex
from interleave.tokenizer import Tokenizer

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "year": {"type": "integer"},
        "kind": {"enum": ["person", "place", "event"]},
        "aliases": {"type": "array", "items": {"type": "string", "maxLength": 40}, "maxItems": 5},
        "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    },
    "required": ["name", "year", "kind", "aliases", "score"],
}
TEXT = '{"name": "Ada Lovelace", "year": 1815, "kind": "person", "aliases": ["Ada"], "score": null}'


def main() -> None:
    tokenizer = Tokenizer(MODEL)
    vocab = ModelConfig.from_dir(MODEL).vocab_size

    def clock() -> float:
        return time.perf_counter() * 1000

    start = clock()
    table = TokenTable(tokenizer.token_bytes, vocab, tokenizer.eos_ids)
    table_ms = clock() - start
    start = clock()
    grammar = TokenGrammar(schema_to_regex(SCHEMA), table)
    compile_ms = clock() - start

    first: list[float] = []
    again: list[float] = []
    state = grammar.start
    for token in [*tokenizer.encode(TEXT), None]:
        for bucket in (first, again):
            start = clock()
            mask = grammar.mask(state)
            bucket.append(clock() - start)
        if token is not None:
            assert mask[token]
            state = grammar.advance(state, token)
    assert mask[list(tokenizer.eos_ids)].all()
    result = {
        "vocabulary": sum(len(tokens) for tokens, _ in table.ends),
        "token_bytes": sum(map(len, tokenizer.token_bytes)),
        "trie_nodes": sum(len(parents) for parents, _ in table.levels),
        "table_ms": round(table_ms, 1),
        "compile_ms": round(compile_ms, 1),
        "dfa_states": len(grammar.dfa.table),
        "first_visit_ms": {"median": statistics.median(first), "max": max(first)},
        "cached_ms": {"median": statistics.median(again), "max": max(again)},
    }
    print(result)
    save("masks", {"environment": environment(), **result})


if __name__ == "__main__":
    main()
