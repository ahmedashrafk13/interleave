from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from interleave.tokenizer import TextStream, Tokenizer

texts = st.text(alphabet="abSTOP é€😀\n", max_size=30)


@given(text=st.text(max_size=30))
def test_round_trip(tokenizer: Tokenizer, text: str) -> None:
    assert tokenizer.decode(tokenizer.encode(text)) == text


@given(text=texts, stops=st.lists(st.sampled_from(["STOP", "TOP ", "a", "é€", "SS"]), max_size=3))
def test_stream_cuts_at_the_first_stop_string(tokenizer, text, stops) -> None:
    """The tiny tokenizer emits one token per byte, so every character is split."""
    stream = TextStream(tokenizer, tuple(stops))
    out = ""
    for token in tokenizer.encode(text):
        piece = stream.push(token)
        assert "\ufffd" not in piece
        out += piece
        if stream.stopped:
            break
    out += stream.finish()

    # Whichever stop string is completed first wins.
    ends = [text.find(s) + len(s) for s in stops if s in text]
    if not ends:
        assert out == text and not stream.stopped
    else:
        seen = text[: min(ends)]
        assert stream.stopped
        assert out == seen[: min(seen.find(s) for s in stops if s in seen)]


def test_text_is_released_as_soon_as_no_stop_string_can_match(tokenizer: Tokenizer) -> None:
    stream = TextStream(tokenizer, ("</end>",))
    pieces = [stream.push(t) for t in tokenizer.encode("ok</e!")]
    assert pieces == ["o", "k", "", "", "", "</e!"]


def test_special_tokens_have_no_text(tokenizer: Tokenizer) -> None:
    ids = tokenizer.encode("<|im_start|>hi<|im_end|>")
    assert len(ids) == 4
    assert tokenizer.decode(ids) == "hi"


def test_chat_template(tokenizer: Tokenizer) -> None:
    text = tokenizer.render_chat([{"role": "user", "content": "hi"}])
    assert text == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
