"""Download the model and the two evaluation sets, pinned to exact revisions."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from common import DATA, MODEL

HUB = "https://huggingface.co"
QWEN = f"{HUB}/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775"
ARC = f"{HUB}/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453"
WIKI = f"{HUB}/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3"

FILES = [
    *((f"{QWEN}/{name}", MODEL / name) for name in (
        "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
        "model.safetensors",
    )),
    (f"{ARC}/ARC-Easy/test-00000-of-00001.parquet", DATA / "arc_easy_test.parquet"),
    (f"{WIKI}/wikitext-2-raw-v1/test-00000-of-00001.parquet", DATA / "wikitext2_test.parquet"),
]  # fmt: skip


def main() -> None:
    for url, path in FILES:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            urllib.request.urlretrieve(url, partial)
            partial.rename(path)
        print(f"{sha256(path)[:16]}  {path.name}")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    main()
