"""Parity with the reference implementations: transformers for the model, PEFT for LoRA."""

from __future__ import annotations

import json
from pathlib import Path

import peft
import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file

from interleave.config import EngineConfig, ModelConfig
from interleave.engine import Engine
from interleave.request import Request, SamplingParams, Sequence
from interleave.scheduler import ScheduledTokens, StepPlan
from interleave.tiny import write_tiny_model

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PROMPT = [5, 99, 23, 42, 8, 200, 17, 3, 3, 61, 250, 7, 90, 14, 180, 33, 2, 71, 19]


@pytest.fixture(scope="module", params=["qwen2", "qwen3"])
def pair(request, tmp_path_factory):
    path = write_tiny_model(tmp_path_factory.mktemp("m") / request.param, request.param)
    reference = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    return path, reference.eval()


def make_engine(path: Path, adapters: dict[str, Path] | None = None) -> Engine:
    config = EngineConfig(num_blocks=32, block_size=4, max_model_len=128)
    return Engine.from_pretrained(path, config, device="cpu", adapters=adapters)


def last_logits(engine: Engine, prompt: list[int], chunks: list[int], adapter=None) -> torch.Tensor:
    """Logits after the prompt, computed in chunks of the given sizes."""
    seq = Sequence(Request("r", prompt, SamplingParams(), adapter=adapter))
    seq.blocks = engine.scheduler.allocator.allocate(-(-len(prompt) // 4))
    start = 0
    for size in chunks:
        item = ScheduledTokens(seq, start, prompt[start : start + size])
        logits, _ = engine.runner.run(StepPlan([item]))
        start += size
    assert start == len(prompt)
    engine.scheduler.allocator.release(seq.blocks)
    return logits[-1]


def test_logits_match_transformers(pair) -> None:
    path, reference = pair
    with torch.no_grad():
        expected = reference(torch.tensor([PROMPT])).logits[0, -1]
    engine = make_engine(path)
    for chunks in ([19], [1] * 19, [7, 4, 8]):
        actual = last_logits(engine, PROMPT, chunks)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)


def test_greedy_tokens_match_transformers(pair) -> None:
    path, reference = pair
    with torch.no_grad():
        expected = reference.generate(
            torch.tensor([PROMPT]), max_new_tokens=40, do_sample=False, eos_token_id=None
        )[0, len(PROMPT) :].tolist()
    request = Request("r", PROMPT, SamplingParams(max_tokens=40, ignore_eos=True))
    assert make_engine(path).generate([request])["r"][0] == expected


def test_lora_matches_peft(pair, tmp_path: Path) -> None:
    path, _ = pair
    base = transformers.AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    adapters = {}
    expected = {}
    for name, targets, rslora in (
        ("small", ["q_proj", "v_proj"], False),
        ("wide", ALL_LINEAR, True),
    ):
        config = peft.LoraConfig(
            r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False, use_rslora=rslora
        )
        torch.manual_seed(len(targets))
        model = peft.get_peft_model(base, config).eval()
        with torch.no_grad():
            expected[name] = model(torch.tensor([PROMPT])).logits[0, -1].clone()
        model.save_pretrained(tmp_path / name)
        adapters[name] = tmp_path / name
        base = model.unload()

    engine = make_engine(path, adapters)
    plain = last_logits(engine, PROMPT, [19])
    for name, reference in expected.items():
        actual = last_logits(engine, PROMPT, [10, 9], adapter=name)
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-5)
        assert (actual - plain).abs().max() > 0.01, "the adapter should change something"


def write_adapter(path: Path, **overrides) -> Path:
    path.mkdir()
    config = {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "bias": "none", **overrides}
    (path / "adapter_config.json").write_text(json.dumps(config))
    key = "base_model.model.model.layers.0.self_attn.q_proj.lora_{}.weight"
    save_file(
        {key.format("A"): torch.ones(2, 64), key.format("B"): torch.ones(64, 2)},
        path / "adapter_model.safetensors",
    )
    return path


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_dora": True}, "use_dora"),
        ({"bias": "all"}, "biases"),
        ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
        ({"peft_type": "IA3"}, "peft_type"),
        ({"r": 3}, "does not fit"),
    ],
)
def test_adapters_that_would_be_misapplied_are_refused(
    tiny_path, tmp_path, overrides, message
) -> None:
    with pytest.raises(ValueError, match=message):
        make_engine(tiny_path, {"x": write_adapter(tmp_path / "x", **overrides)})


def test_incomplete_checkpoint_is_refused(tiny_path: Path, tmp_path: Path) -> None:
    weights = load_file(tiny_path / "model.safetensors")
    del weights["model.layers.1.mlp.up_proj.weight"]
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (tmp_path / name).write_bytes((tiny_path / name).read_bytes())
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing weights"):
        make_engine(tmp_path)


def test_unsupported_architecture_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"model_type": "mamba"}')
    with pytest.raises(ValueError, match="mamba"):
        ModelConfig.from_dir(tmp_path)
