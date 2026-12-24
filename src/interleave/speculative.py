"""Prompt lookup drafting: guess that a phrase seen earlier will continue the same way.

There is no draft model. The last few tokens are searched for in the prompt and the output so
far, and whatever followed them last time is proposed. The guesses are then checked by the real
model in a single forward pass, so output quality does not change; only the number of passes does.
"""

from __future__ import annotations

from array import array

_WIDTH = array("i").itemsize


def prompt_lookup(
    tokens: list[int], limit: int, max_ngram: int = 3, min_ngram: int = 2
) -> list[int]:
    haystack = array("i", tokens).tobytes()
    for size in range(min(max_ngram, len(tokens) - 1), min_ngram - 1, -1):
        needle = haystack[-size * _WIDTH :]
        end = len(haystack) - _WIDTH
        while True:
            at = haystack.rfind(needle, 0, end)
            if at < 0:
                break
            if at % _WIDTH == 0:
                follow = at // _WIDTH + size
                return tokens[follow : follow + limit]
            end = at + len(needle) - 1  # matched across a token boundary; keep looking left
    return []
