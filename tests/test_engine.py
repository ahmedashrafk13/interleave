from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from interleave.config import EngineConfig
from interleave.engine import Engine
from interleave.request import FinishReason, Request, SamplingParams

SHARED = [7, 81, 3, 150, 22, 9, 64, 210, 33, 5, 5, 118]


def workload(seed: int, size: int = 8) -> list[Request]:
    """Requests with mixed lengths and settings, some of which start with the same tokens."""
    rng = random.Random(seed)
    out = []
    for i in range(size):
        prompt = SHARED[: rng.choice([0, 8, 12])] + [
            rng.randrange(256) for _ in range(rng.randint(1, 30))
        ]
        params = SamplingParams(
            max_tokens=rng.randint(1, 24),
            temperature=rng.choice([0.0, 0.0, 0.9]),
            top_p=rng.choice([1.0, 0.8]),
            seed=i,
            ignore_eos=True,
            n=rng.choice([1, 1, 2]),
        )
        out.append(Request(str(i), prompt, params))
    return out


def run_staggered(engine: Engine, requests: list[Request], gap: int) -> dict[str, list[list[int]]]:
    """Add a request every `gap` iterations, as if they arrived over time."""
    out: dict[str, list[list[int]]] = {r.id: [[] for _ in range(r.params.n)] for r in requests}
    pending = list(requests)
    step = 0
    while pending or engine.has_work:
        if pending and step % gap == 0:
            engine.add(pending.pop(0))
        for output in engine.step():
            out[output.request.id][output.index].extend(output.tokens)
        step += 1
    assert engine.scheduler.allocator.num_used == 0
    return out


@settings(max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    seed=st.integers(0, 10_000),
    gap=st.integers(1, 6),
    num_blocks=st.sampled_from([10, 16, 128]),
    budget=st.sampled_from([24, 64]),
    prefix_caching=st.booleans(),
    draft=st.sampled_from([0, 3]),
)
def test_output_does_not_depend_on_the_neighbours(
    make_engine, seed, gap, num_blocks, budget, prefix_caching, draft
) -> None:
    """Batching, chunking, caching, eviction and speculation may change timing, never tokens."""
    alone = make_engine(max_num_seqs=2, prefix_caching=False)
    expected = {}
    for request in workload(seed):
        expected.update(alone.generate([request]))
    crowded = make_engine(
        num_blocks=num_blocks,
        max_num_seqs=6,
        max_tokens_per_step=budget,
        prefix_caching=prefix_caching,
        max_draft_tokens=draft,
    )
    assert run_staggered(crowded, workload(seed), gap) == expected


def test_that_workload_really_preempts_and_hits_the_cache(make_engine) -> None:
    engine = make_engine(num_blocks=10, max_num_seqs=6)
    run_staggered(engine, workload(1), gap=1)
    assert engine.scheduler.num_preemptions > 0
    assert engine.scheduler.prefix_hits > 0


def test_mixed_adapters_in_one_batch(make_engine, tmp_path) -> None:
    from test_model import write_adapter

    adapter = write_adapter(tmp_path / "x", lora_alpha=1)
    prompts = [[*SHARED, i] for i in range(4)]

    def requests() -> list[Request]:
        params = SamplingParams(max_tokens=12, ignore_eos=True)
        return [
            Request(str(i), p, params, adapter="x" if i % 2 else None)
            for i, p in enumerate(prompts)
        ]

    engine = make_engine({"x": adapter})
    together = engine.generate(requests())
    apart = {}
    for request in requests():
        apart.update(make_engine({"x": adapter}, prefix_caching=False).generate([request]))
    assert together == apart
    other = make_engine().generate([Request("1", prompts[1], requests()[1].params)])
    assert other["1"] != together["1"], "the adapter should change the output"


def test_speculation_saves_iterations_on_repetitive_output(make_engine) -> None:
    def steps(draft: int) -> tuple[int, list[int]]:
        engine = make_engine(max_draft_tokens=draft)
        grammar = engine.grammars.compile("(?:abcdefgh){8}")
        params = SamplingParams(max_tokens=64, ignore_eos=True, grammar=grammar)
        engine.add(Request("r", [1, 2, 3], params))
        tokens: list[int] = []
        count = 0
        while engine.has_work:
            count += 1
            for output in engine.step():
                tokens += output.tokens
        return count, tokens

    slow, expected = steps(0)
    fast, actual = steps(4)
    assert actual == expected
    assert fast < slow / 2


def test_sampling_follows_the_model_distribution(make_engine) -> None:
    """First tokens of many seeds against the exact probabilities (chi-square, fixed seeds)."""
    engine = make_engine(max_num_seqs=16)
    captured = []
    run = engine.runner.run

    def spy(plan):
        logits, rows = run(plan)
        captured.append(logits[0].clone())
        return logits, rows

    engine.runner.run = spy  # type: ignore[method-assign]
    draws = 4000
    params = [SamplingParams(max_tokens=1, temperature=0.7, seed=i) for i in range(draws)]
    counts = Counter(engine.generate([Request("r", SHARED, p)])["r"][0][0] for p in params)
    probs = torch.softmax(captured[0] / 0.7, 0)
    common = [t for t in range(len(probs)) if probs[t] * draws >= 5]
    expected = [float(probs[t]) * draws for t in common]
    chi2 = sum((counts[t] - e) ** 2 / e for t, e in zip(common, expected, strict=True))
    assert len(common) > 5
    # Mean k, standard deviation sqrt(2k); four of those above the mean is a wide margin.
    assert chi2 < len(common) + 4 * (2 * len(common)) ** 0.5


def test_top_p_keeps_the_smallest_sufficient_set() -> None:
    from interleave.sampling import Draw, sample

    probs = torch.tensor([0.1, 0.4, 0.2, 0.3])
    rows = [i / 200 for i in range(200)]
    logits = probs.log().repeat(len(rows), 1)
    picked = Counter(sample(logits, [Draw(1.0, 0.65, u) for u in rows]))
    assert set(picked) == {1, 3}
    assert picked[1] == pytest.approx(200 * 4 / 7, abs=2)


def test_schema_constrained_output_is_valid_json(make_engine) -> None:
    from interleave.constrain import schema_to_regex

    schema = {
        "type": "object",
        "properties": {
            "tag": {"enum": ["red", "green"]},
            "items": {"type": "array", "items": {"type": "boolean"}, "maxItems": 3},
        },
        "required": ["tag", "items"],
    }
    engine = make_engine()
    grammar = engine.grammars.compile(schema_to_regex(schema))
    requests = [
        Request(
            str(i),
            [i + 1],
            SamplingParams(max_tokens=200, temperature=1.0, seed=i, grammar=grammar),
        )
        for i in range(12)
    ]
    for tokens in engine.generate(requests).values():
        value = json.loads(engine.tokenizer.decode(tokens[0]))
        assert value["tag"] in ("red", "green")
        assert all(isinstance(x, bool) for x in value["items"])


def test_stop_string_ends_generation(make_engine) -> None:
    engine = make_engine()
    grammar = engine.grammars.compile("(?:one two )+")
    params = SamplingParams(max_tokens=50, stop=("two",), grammar=grammar, ignore_eos=True)
    engine.add(Request("r", [1], params))
    text, reason = "", None
    while engine.has_work:
        for output in engine.step():
            text += output.text
            reason = output.finish_reason
    assert (text, reason) == ("one ", FinishReason.STOP)


def test_abort_frees_running_and_waiting_requests(make_engine) -> None:
    engine = make_engine(max_num_seqs=2)
    params = SamplingParams(max_tokens=100, ignore_eos=True)
    for i in range(3):
        engine.add(Request(str(i), [1, 2, 3], params))
    engine.step()
    assert len(engine.scheduler.running) == 2 and len(engine.scheduler.waiting) == 1
    engine.abort("0")
    engine.abort("2")
    engine.abort("unknown")
    assert len(engine.scheduler.running) == 1 and not engine.scheduler.waiting
    engine.abort("1")
    assert not engine.has_work
    assert engine.scheduler.allocator.num_used == 0


def test_bad_requests_are_refused_before_they_reach_the_model(make_engine) -> None:
    engine = make_engine()
    with pytest.raises(ValueError, match="vocabulary"):
        engine.add(Request("r", [100_000], SamplingParams()))
    with pytest.raises(ValueError, match="unknown adapter"):
        engine.add(Request("r", [1], SamplingParams(), adapter="nope"))
    assert not engine.has_work


def test_the_default_dtype_on_a_cpu_is_fp32(tiny_path: Path) -> None:
    engine = Engine.from_pretrained(tiny_path, EngineConfig(num_blocks=64), device="cpu")
    assert engine.runner.model.embed_tokens.weight.dtype == torch.float32
