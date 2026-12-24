"""Translate a JSON schema into a regular expression for compact JSON.

The approach follows Outlines (Willard and Louf, 2023). A regular expression cannot describe
unbounded nesting, so recursive schemas are rejected. Keywords that would be ignored are rejected
too: a client should get an error, not output that quietly breaks its schema.
"""

from __future__ import annotations

import json
from typing import Any

from interleave.constrain.errors import GrammarError
from interleave.constrain.regex import without_characters

Schema = dict[str, Any]

_CHAR = r'(?:[^"\\\x00-\x1f\x7f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))'
_NEEDS_ESCAPE = [(0x00, 0x1F), (0x22, 0x22), (0x5C, 0x5C)]
_INTEGER = r"-?(?:0|[1-9][0-9]{0,15})"
_NUMBER = _INTEGER + r"(?:\.[0-9]{1,15})?(?:[eE][+-]?[0-9]{1,3})?"
_COMMA = ", ?"
_COLON = ": ?"
_MAX_DEPTH = 16

_ANNOTATIONS = {
    "$schema", "$id", "$comment", "$defs", "definitions",
    "title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly",
}  # fmt: skip
_KEYWORDS: dict[str, set[str]] = {
    "object": {"properties", "required", "additionalProperties"},
    "array": {"items", "minItems", "maxItems"},
    "string": {"minLength", "maxLength", "pattern"},
    "integer": set(),
    "number": set(),
    "boolean": set(),
    "null": set(),
}


def escape(text: str) -> str:
    return "".join("\\" + c if c in r"\.^$|?*+()[]{}/-" else c for c in text)


def schema_to_regex(schema: Schema | bool) -> str:
    return _Translator(schema if isinstance(schema, dict) else {}).convert(schema, 0)


class _Translator:
    def __init__(self, root: Schema) -> None:
        self.root = root

    def convert(self, schema: Schema | bool, depth: int) -> str:
        if depth > _MAX_DEPTH:
            raise GrammarError("schema is recursive or nested too deeply")
        if not isinstance(schema, dict):
            raise GrammarError("schema must be an object")
        if "$ref" in schema:
            self._only(schema, {"$ref"})
            return self.convert(self._resolve(schema["$ref"]), depth + 1)
        if "const" in schema:
            self._only(schema, {"const", "type"})
            return self._literal(schema["const"])
        if "enum" in schema:
            self._only(schema, {"enum", "type"})
            if not schema["enum"]:
                raise GrammarError("enum must not be empty")
            return self._any(self._literal(v) for v in schema["enum"])
        for key in ("anyOf", "oneOf"):
            if key in schema:
                self._only(schema, {key})
                return self._any(self.convert(s, depth + 1) for s in schema[key])
        kind = schema.get("type", "object" if "properties" in schema else None)
        if isinstance(kind, list):
            return self._any(self.convert({**schema, "type": k}, depth + 1) for k in kind)
        if kind not in _KEYWORDS:
            raise GrammarError(f"schema needs a known type, got {kind!r}")
        self._only(schema, _KEYWORDS[kind] | {"type"})
        if kind == "object":
            return self._object(schema, depth)
        if kind == "array":
            return self._array(schema, depth)
        if kind == "string":
            return self._string(schema)
        return {
            "integer": _INTEGER,
            "number": _NUMBER,
            "boolean": "(?:true|false)",
            "null": "null",
        }[kind]

    def _only(self, schema: Schema, allowed: set[str]) -> None:
        unknown = set(schema) - allowed - _ANNOTATIONS
        if unknown:
            raise GrammarError(f"unsupported schema keywords: {sorted(unknown)}")

    def _resolve(self, ref: str) -> Schema:
        if not ref.startswith("#/"):
            raise GrammarError(f"only local $ref is supported, got {ref!r}")
        node: Any = self.root
        for part in ref[2:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or key not in node:
                raise GrammarError(f"$ref {ref!r} does not exist")
            node = node[key]
        return node  # type: ignore[no-any-return]

    @staticmethod
    def _literal(value: Any) -> str:
        return escape(json.dumps(value, ensure_ascii=False))

    @staticmethod
    def _any(options: Any) -> str:
        return "(?:" + "|".join(options) + ")"

    def _string(self, schema: Schema) -> str:
        if "pattern" in schema:
            if "minLength" in schema or "maxLength" in schema:
                raise GrammarError("pattern cannot be combined with minLength or maxLength")
            # A quote or a control character would need escaping, and then the escaped text would
            # no longer match the pattern. Leaving them out keeps both the JSON and the pattern
            # valid.
            return f'"{without_characters(schema["pattern"], _NEEDS_ESCAPE)}"'
        low = schema.get("minLength", 0)
        high = schema.get("maxLength", "")
        return f'"{_CHAR}{{{low},{high}}}"'

    def _array(self, schema: Schema, depth: int) -> str:
        if "items" not in schema:
            raise GrammarError("array schemas need items")
        item = self.convert(schema["items"], depth + 1)
        low, high = schema.get("minItems", 0), schema.get("maxItems")
        if high == 0:
            return r"\[\]"
        rest = f"{{{max(low - 1, 0)},{'' if high is None else high - 1}}}"
        body = f"{item}(?:{_COMMA}{item}){rest}"
        return rf"\[(?:{body})?\]" if low == 0 else rf"\[{body}\]"

    def _object(self, schema: Schema, depth: int) -> str:
        """Properties appear in the order the schema lists them; optional ones may be left out."""
        if schema.get("additionalProperties"):
            raise GrammarError("additionalProperties must be false or absent")
        required = set(schema.get("required", ()))
        properties = schema.get("properties", {})
        if required - set(properties):
            raise GrammarError(f"required names unknown properties: {required - set(properties)}")
        fields = [
            (f"{self._literal(name)}{_COLON}{self.convert(sub, depth + 1)}", name in required)
            for name, sub in properties.items()
        ]
        # Whether a field needs a comma depends on whether any field came before it. Fields after
        # the first required one always do; before it, each optional field carries its own comma.
        pivot = next((i for i, (_, needed) in enumerate(fields) if needed), None)
        if pivot is not None:
            body = "".join(f"(?:{f}{_COMMA})?" for f, _ in fields[:pivot]) + fields[pivot][0]
            body += self._tail(fields[pivot + 1 :])
        elif fields:
            starts = [f + self._tail(fields[i + 1 :]) for i, (f, _) in enumerate(fields)]
            body = self._any(starts) + "?"
        else:
            body = ""
        return rf"\{{{body}\}}"

    @staticmethod
    def _tail(fields: list[tuple[str, bool]]) -> str:
        return "".join(
            f"{_COMMA}{field}" if needed else f"(?:{_COMMA}{field})?" for field, needed in fields
        )
