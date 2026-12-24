"""Throughput without HTTP or arrival times: all requests are there from the start.

* transformers `generate`, one request at a time and in padded batches of 16, against this engine
* prompt-lookup speculation on text that repeats its prompt and on text that does not
* one batch that mixes several LoRA adapters, against the same batch without adapters
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from common import DATA, MODEL, Monitor, environment, load_runs, peak_gpu_mb, save
from interleave.config import EngineConfig, ModelConfig
from interleave.engine import Engine
from interleave.model import lora_shapes
from interleave.request import Request, SamplingParams
from loadgen import poisson_jobs
from parity import DTYPES
from server import prioritize
from sweep import corpus

DTYPE = "fp32"


def build(adapters: dict[str, Path] | None = None, **overrides: Any) -> Engine:
    config = EngineConfig(**{"num_blocks": 1024, "prefix_caching": False, **overrides})
    return Engine.from_pretrained(MODEL, config, dtype=DTYPES[DTYPE], adapters=adapters)


def timed(engine: Engine, requests: list[Request]) -> dict[str, float]:
    start = time.perf_counter()
    out = engine.generate(requests)
    seconds = time.perf_counter() - start
    tokens = sum(len(ids) for outputs in out.values() for ids in outputs)
    return {"seconds": seconds, "output_tokens": tokens, "tokens_per_second": tokens / seconds}


def transformers_generate(jobs: list[Any], batch: int) -> dict[str, float]:
    import transformers

    dtype = DTYPES[DTYPE]
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()
    warm = torch.ones(1, 16, dtype=torch.long, device="cuda")
    model.generate(warm, attention_mask=warm, max_new_tokens=8, do_sample=False)
    start = time.perf_counter()
    for i in range(0, len(jobs), batch):
        group = jobs[i : i + batch]
        width = max(len(j.prompt) for j in group)
        # Every row runs until the longest one is done; tokens nobody asked for do not count.
        steps = max(j.max_tokens for j in group)
        ids = torch.tensor([[0] * (width - len(j.prompt)) + j.prompt for j in group])
        mask = torch.tensor([[0] * (width - len(j.prompt)) + [1] * len(j.prompt) for j in group])
        model.generate(
            ids.cuda(),
            attention_mask=mask.cuda(),
            max_new_tokens=steps,
            min_new_tokens=steps,
            do_sample=False,
        )
    seconds = time.perf_counter() - start
    tokens = sum(j.max_tokens for j in jobs)
    return {"seconds": seconds, "output_tokens": tokens, "tokens_per_second": tokens / seconds}


def interleave_generate(jobs: list[Any], seats: int) -> dict[str, float]:
    engine = build(max_num_seqs=seats)
    timed(engine, [Request("warm", [1] * 16, SamplingParams(max_tokens=8, ignore_eos=True))])
    requests = [
        Request(str(i), j.prompt, SamplingParams(max_tokens=j.max_tokens, ignore_eos=True))
        for i, j in enumerate(jobs)
    ]
    return timed(engine, requests)


def passages(engine: Engine, count: int) -> list[str]:
    import pyarrow.parquet as pq

    rows = pq.read_table(DATA / "wikitext2_test.parquet").column("text").to_pylist()
    texts = [r.strip() for r in rows if 60 <= len(engine.tokenizer.encode(r)) <= 120]
    return random.Random(0).sample(texts, count)


def speculation(draft: int, task: str) -> dict[str, float]:
    engine = build(max_draft_tokens=draft, max_num_seqs=4)
    instruction = {
        "copying": "Repeat the following text exactly, word for word:\n\n",
        "open-ended": "Write a short story inspired by this text:\n\n",
    }[task]
    requests = []
    for i, text in enumerate(passages(engine, 12)):
        prompt = engine.tokenizer.render_chat([{"role": "user", "content": instruction + text}])
        ids = engine.tokenizer.encode(prompt)
        requests.append(Request(str(i), ids, SamplingParams(max_tokens=128)))
    result = timed(engine, requests)
    proposed = engine.metrics.draft_tokens._value.get()
    accepted = engine.metrics.accepted_tokens._value.get()
    result["acceptance"] = accepted / proposed if proposed else 0.0
    return result


def random_adapter(path: Path, seed: int, rank: int = 16) -> Path:
    """Rank 16 on every attention and MLP projection. The speed does not depend on the values."""
    from safetensors.torch import save_file

    path.mkdir()
    generator = torch.Generator().manual_seed(seed)
    weights = {}
    for module, (n_in, n_out) in lora_shapes(ModelConfig.from_dir(MODEL)).items():
        key = f"base_model.model.model.{module}"
        weights[f"{key}.lora_A.weight"] = torch.randn(rank, n_in, generator=generator) * 0.01
        weights[f"{key}.lora_B.weight"] = torch.randn(n_out, rank, generator=generator) * 0.01
    save_file(weights, path / "adapter_model.safetensors")
    config = {"peft_type": "LORA", "r": rank, "lora_alpha": rank}
    (path / "adapter_config.json").write_text(json.dumps(config))
    return path


def lora(count: int) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as folder:
        names = [f"a{i}" for i in range(count)]
        engine = build({n: random_adapter(Path(folder) / n, i) for i, n in enumerate(names)})
    params = SamplingParams(max_tokens=64, ignore_eos=True)
    requests = [
        Request(str(i), [100 + i] * 64, params, adapter=names[i % count] if count else None)
        for i in range(32)
    ]
    return timed(engine, requests)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--only", nargs="*", default=["generate", "speculation", "lora"])
    args = parser.parse_args()
    prioritize()
    torch.cuda.set_per_process_memory_fraction(0.9)
    jobs = poisson_jobs(corpus(), 1.0, args.requests, seed=7)
    cases: dict[str, Callable[[], dict[str, float]]] = {
        "generate/transformers, one by one": lambda: transformers_generate(jobs, 1),
        "generate/transformers, batches of 16": lambda: transformers_generate(jobs, 16),
        "generate/interleave, one by one": lambda: interleave_generate(jobs, 1),
        "generate/interleave, 16 seats": lambda: interleave_generate(jobs, 16),
        "speculation/copying, no draft": lambda: speculation(0, "copying"),
        "speculation/copying, draft 6": lambda: speculation(6, "copying"),
        "speculation/open-ended, no draft": lambda: speculation(0, "open-ended"),
        "speculation/open-ended, draft 6": lambda: speculation(6, "open-ended"),
        "lora/no adapter": lambda: lora(0),
        "lora/1 adapter": lambda: lora(1),
        "lora/4 adapters": lambda: lora(4),
    }
    runs = load_runs("offline")
    done = {(r["case"], r["repeat"]) for r in runs}
    for repeat in range(args.repeats):
        for case, run in cases.items():
            if case.split("/")[0] not in args.only or (case, repeat) in done:
                continue
            with Monitor() as monitor:
                result = run()
            result["peak_gpu_mb"] = peak_gpu_mb()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            print(repeat, case, {k: round(v, 3) for k, v in result.items()}, flush=True)
            runs.append({"case": case, "repeat": repeat, **result, "machine": monitor.summary()})
            save("offline", {"environment": environment(), "dtype": DTYPE, "runs": runs})


if __name__ == "__main__":
    main()
