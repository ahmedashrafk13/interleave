from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import settings

from interleave.config import EngineConfig
from interleave.engine import Engine
from interleave.tiny import write_tiny_model
from interleave.tokenizer import Tokenizer

# Shared CI machines are slow in bursts; a deadline would only add flaky failures.
settings.register_profile("default", deadline=None)
settings.load_profile("default")


@pytest.fixture(scope="session")
def tiny_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_tiny_model(tmp_path_factory.mktemp("models") / "tiny")


@pytest.fixture(scope="session")
def tokenizer(tiny_path: Path) -> Tokenizer:
    return Tokenizer(tiny_path)


@pytest.fixture
def make_engine(tiny_path: Path):
    def make(adapters: dict[str, Path] | None = None, **overrides) -> Engine:
        settings = {"num_blocks": 256, "block_size": 8, "max_model_len": 512, **overrides}
        return Engine.from_pretrained(
            tiny_path, EngineConfig(**settings), device="cpu", adapters=adapters
        )

    return make
