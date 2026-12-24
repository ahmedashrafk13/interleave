"""Precision: what each format saves in memory, costs in speed, and costs in quality.

Quality is measured two ways: perplexity on WikiText-2, and accuracy on ARC-Easy, scored by which
answer letter the model finds most likely. Every scheme sees the same text and questions, so the
differences are paired and get a paired bootstrap interval.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from typing import Any

import numpy as np
import torch

from common import DATA, MODEL, Monitor, environment, peak_gpu_mb, save
from interleave.config import EngineConfig, Quantization
from interleave.engine import Engine
from interleave.model import weight_bytes
from interleave.request import Request, SamplingParams, Sequence
from interleave.runner import ModelRunner
from interleave.scheduler import ScheduledTokens, StepPlan

# int8 and int4 weights are expanded to fp32 for the matrix product.
SCHEMES: dict[str, tuple[torch.dtype, Quantization]] = {
    "fp32": (torch.float32, "none"),
    "fp16": (torch.float16, "none"),
    "bf16": (torch.bfloat16, "none"),
    "int8": (torch.float32, "int8"),
    "int4": (torch.float32, "int4"),
}
BASE = "fp32"
WINDOW = 512
BLOCK = 16


def wikitext(engine: Engine) -> list[int]:
    import pyarrow.parquet as pq

    rows = pq.read_table(DATA / "wikitext2_test.parquet").column("text").to_pylist()
    return engine.tokenizer.encode("".join(rows))


@torch.inference_mode()
def token_losses(runner: ModelRunner, tokens: list[int]) -> torch.Tensor:
    """Negative log-likelihood of every token after the first, using the serving code path."""
    seq = Sequence(Request("score", tokens, SamplingParams()))
    seq.blocks = list(range(-(-len(tokens) // BLOCK)))
    # Marking all but the first token as a draft makes the runner return logits for every row.
    item = ScheduledTokens(seq, 0, tokens, num_draft=len(tokens) - 1)
    seq.tokens = tokens[:1]
    logits, _ = runner.run(StepPlan([item]))
    target = torch.tensor(tokens[1:], device=logits.device)
    return torch.nn.functional.cross_entropy(logits[:-1], target, reduction="none").cpu()


@torch.inference_mode()
def arc_correct(engine: Engine, count: int) -> list[bool]:
    import pyarrow.parquet as pq

    out = []
    for row in pq.read_table(DATA / "arc_easy_test.parquet").to_pylist()[:count]:
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        options = "\n".join(f"{a}. {b}" for a, b in zip(labels, texts, strict=True))
        question = f"{row['question']}\n{options}\nAnswer with the letter of the correct option."
        prompt = engine.tokenizer.render_chat([{"role": "user", "content": question}])
        ids = engine.tokenizer.encode(prompt)
        seq = Sequence(Request("score", ids, SamplingParams()))
        seq.blocks = list(range(-(-len(ids) // BLOCK)))
        logits, _ = engine.runner.run(StepPlan([ScheduledTokens(seq, 0, ids)]))
        letters = [engine.tokenizer.encode(label)[0] for label in labels]
        best = labels[int(logits[0, letters].argmax())]
        out.append(best == row["answerKey"])
    return out


def decode_speed(engine: Engine, corpus: list[int], batch: int, steps: int = 48) -> float:
    """Decode tokens per second with `batch` sequences, prefill excluded."""
    params = SamplingParams(max_tokens=steps + 8, ignore_eos=True)
    for i in range(batch):
        prompt = corpus[i * 128 : (i + 1) * 128]
        engine.add(Request(f"speed-{time.perf_counter_ns()}-{i}", prompt, params))
    while any(s.remaining > 1 for s in engine.scheduler.running) or engine.scheduler.waiting:
        engine.step()
    engine.step()
    start = time.perf_counter()
    tokens = sum(len(o.tokens) for _ in range(steps) for o in engine.step())
    seconds = time.perf_counter() - start
    while engine.has_work:
        engine.step()
    return tokens / seconds


@torch.inference_mode()
def prefill_speed(engine: Engine, corpus: list[int], chunk: int = 256, rounds: int = 6) -> float:
    """Prompt tokens per second when computing full chunks one after the other."""
    seq = Sequence(Request("prefill", corpus[: chunk * rounds], SamplingParams()))
    seq.blocks = list(range(-(-len(seq.tokens) // BLOCK)))
    plans = [
        StepPlan([ScheduledTokens(seq, at, seq.tokens[at : at + chunk])])
        for at in range(0, len(seq.tokens), chunk)
    ]
    engine.runner.run(plans[0])
    torch.cuda.synchronize()
    start = time.perf_counter()
    for plan in plans:
        engine.runner.run(plan)
    torch.cuda.synchronize()
    return len(seq.tokens) / (time.perf_counter() - start)


def bootstrap(per_item: np.ndarray, seed: int = 0, rounds: int = 10_000) -> list[float]:
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(per_item), (rounds, len(per_item)))
    low, high = np.percentile(per_item[picks].mean(1), [2.5, 97.5])
    return [float(low), float(high)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=100)
    parser.add_argument("--questions", type=int, default=1000)
    parser.add_argument("--speed-repeats", type=int, default=5)
    args = parser.parse_args()

    schemes: dict[str, Any] = {}
    losses: dict[str, np.ndarray] = {}
    correct: dict[str, np.ndarray] = {}
    with Monitor() as monitor:
        for scheme, (dtype, quantization) in SCHEMES.items():
            config = EngineConfig(
                num_blocks=1024, block_size=BLOCK, max_model_len=2048, prefix_caching=False
            )
            engine = Engine.from_pretrained(MODEL, config, dtype=dtype, quantization=quantization)
            gc.collect()
            torch.cuda.empty_cache()
            size = weight_bytes(engine.runner.model)
            corpus = wikitext(engine)
            speeds = {
                batch: [decode_speed(engine, corpus, batch) for _ in range(args.speed_repeats)]
                for batch in (1, 8)
            }
            prefill = [prefill_speed(engine, corpus) for _ in range(args.speed_repeats)]
            windows = [corpus[i * WINDOW : (i + 1) * WINDOW] for i in range(args.windows)]
            losses[scheme] = np.array(
                [token_losses(engine.runner, w).mean().item() for w in windows]
            )
            correct[scheme] = np.array(arc_correct(engine, args.questions), dtype=float)
            schemes[scheme] = {
                "weights_mb": size / 1e6,
                "peak_gpu_mb": peak_gpu_mb(),
                "perplexity": math.exp(losses[scheme].mean()),
                "arc_easy_accuracy": correct[scheme].mean(),
                "decode_tokens_per_second": {str(b): v for b, v in speeds.items()},
                "prefill_tokens_per_second": prefill,
            }
            if scheme != BASE:
                gap = losses[scheme] - losses[BASE]
                schemes[scheme]["perplexity_ratio"] = math.exp(gap.mean())
                schemes[scheme]["perplexity_ratio_ci95"] = [math.exp(x) for x in bootstrap(gap)]
                drop = correct[scheme] - correct[BASE]
                schemes[scheme]["accuracy_change"] = drop.mean()
                schemes[scheme]["accuracy_change_ci95"] = bootstrap(drop)
            print(scheme, schemes[scheme])
            del engine
    save(
        "quality",
        {
            "environment": environment(),
            "windows": args.windows,
            "window_tokens": WINDOW,
            "questions": args.questions,
            "machine": monitor.summary(),
            "schemes": schemes,
            "window_losses": {k: v.round(5).tolist() for k, v in losses.items()},
        },
    )


if __name__ == "__main__":
    main()
