from __future__ import annotations

import codecs
import json
from pathlib import Path
from typing import Any

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer as HfTokenizer


def _byte_alphabet() -> dict[str, int]:
    """Inverse of GPT-2's mapping from bytes to printable characters."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out = {chr(b): b for b in keep}
    for extra, b in enumerate(b for b in range(256) if b not in keep):
        out[chr(256 + extra)] = b
    return out


class Tokenizer:
    """Byte-level BPE tokenizer plus the chat template that ships with the model."""

    def __init__(self, path: Path) -> None:
        self._inner = HfTokenizer.from_file(str(path / "tokenizer.json"))
        if type(self._inner.decoder).__name__ != "ByteLevel":
            raise ValueError("only byte-level BPE tokenizers are supported")
        settings = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.eos_ids = self._read_eos_ids(path, settings)
        self.token_bytes = self._read_token_bytes()
        template = settings.get("chat_template")
        if (path / "chat_template.jinja").exists():
            template = (path / "chat_template.jinja").read_text(encoding="utf-8")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = self._raise
        env.filters["tojson"] = self._to_json
        self._template = env.from_string(template) if template else None

    def encode(self, text: str) -> list[int]:
        ids: list[int] = self._inner.encode(text, add_special_tokens=False).ids
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.bytes_of(i) for i in ids).decode("utf-8", errors="replace")

    def bytes_of(self, token: int) -> bytes:
        """The raw bytes of a token; empty for special tokens and unused ids."""
        return self.token_bytes[token] if token < len(self.token_bytes) else b""

    def render_chat(self, messages: list[dict[str, Any]]) -> str:
        if self._template is None:
            raise ValueError("this model has no chat template")
        try:
            return self._template.render(messages=messages, add_generation_prompt=True)
        except TemplateError as error:
            raise ValueError(f"chat template rejected the messages: {error}") from error

    @staticmethod
    def _raise(message: str) -> None:
        raise TemplateError(message)

    @staticmethod
    def _to_json(value: Any, indent: int | None = None) -> str:
        return json.dumps(value, ensure_ascii=False, indent=indent)

    def _read_eos_ids(self, path: Path, settings: dict[str, Any]) -> tuple[int, ...]:
        ids = None
        config = path / "generation_config.json"
        if config.exists():
            ids = json.loads(config.read_text(encoding="utf-8")).get("eos_token_id")
        if ids is None:
            token = settings["eos_token"]
            ids = self._inner.token_to_id(token if isinstance(token, str) else token["content"])
        if ids is None:
            raise ValueError("the end-of-text token is not in the vocabulary")
        return tuple(ids) if isinstance(ids, list) else (ids,)

    def _read_token_bytes(self) -> list[bytes]:
        alphabet = _byte_alphabet()
        added = self._inner.get_added_tokens_decoder()
        vocab = self._inner.get_vocab(with_added_tokens=True)
        out = [b""] * (max(vocab.values()) + 1)
        for text, token in vocab.items():
            if token not in added:
                out[token] = bytes(alphabet[c] for c in text)
            elif not added[token].special:
                out[token] = text.encode()
        return out


class TextStream:
    """Turns tokens into text as they arrive, and watches for stop strings.

    Two things can make text wait: a token may end inside a multi-byte character, and the end of
    the text so far may be the beginning of a stop string. Nothing is emitted until it is certain.
    """

    def __init__(self, tokenizer: Tokenizer, stop: tuple[str, ...] = ()) -> None:
        self._tokenizer = tokenizer
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._stop = stop
        self._held = ""
        self.stopped = False

    def push(self, token: int) -> str:
        return self._emit(self._decoder.decode(self._tokenizer.bytes_of(token)))

    def finish(self) -> str:
        if self.stopped:
            return ""
        text = self._emit(self._decoder.decode(b"", final=True))
        if self.stopped:
            return text
        text, self._held = text + self._held, ""
        return text

    def _emit(self, new: str) -> str:
        text = self._held + new
        hits = [at for at in (text.find(s) for s in self._stop) if at >= 0]
        if hits:
            self.stopped = True
            self._held = ""
            return text[: min(hits)]
        keep = 0
        for stop in self._stop:
            for size in range(min(len(stop) - 1, len(text)), keep, -1):
                if text.endswith(stop[:size]):
                    keep = size
                    break
        self._held = text[len(text) - keep :]
        return text[: len(text) - keep]
