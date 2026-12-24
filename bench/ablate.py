"""One change at a time under the same traffic.

* prefix: every prompt starts with the same 512 tokens; prefix caching on and off
* memory: the same requests with less and less KV memory
* chunk: long prompts mixed with decodes, for different per-iteration token budgets
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field

from common import Monitor, environment, load_runs, save
from loadgen import poisson_jobs, raw, replay, summarize
from server import interleave_server, prioritize
from sweep import corpus

COUNTERS = {
    "preemptions": "interleave_preemptions_total",
    "generated_tokens": "interleave_generated_tokens_total",
}


@dataclass(frozen=True)
class Experiment:
    variants: dict[str, list[str]]
    rate: float
    prompt_median: float = 128
    output_median: float = 64
    shared_prefix: int = 0
    base: list[str] = field(default_factory=list)


EXPERIMENTS = {
    "prefix": Experiment(
        {"cache on": [], "cache off": ["--no-prefix-caching"]}, rate=1.5, shared_prefix=512
    ),
    "memory": Experiment(
        {f"{n} blocks": ["--num-blocks", str(n)] for n in (1024, 256, 128, 80)},
        rate=2.0,
        # Prefix caching is off so that the only difference is how much memory there is.
        base=["--no-prefix-caching"],
    ),
    "chunk": Experiment(
        {f"budget {n}": ["--max-tokens-per-step", str(n)] for n in (32, 128, 256, 1024)},
        rate=1.0,
        prompt_median=512,
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=list(EXPERIMENTS))
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    experiment = EXPERIMENTS[args.experiment]

    text = corpus()
    prefix = text[-experiment.shared_prefix :] if experiment.shared_prefix else None
    prioritize()
    runs = load_runs(args.experiment)
    done = {(r["variant"], r["repeat"]) for r in runs}
    for repeat in range(args.repeats):
        for variant, options in experiment.variants.items():
            if (variant, repeat) in done:
                continue
            jobs = poisson_jobs(
                text[: len(text) - experiment.shared_prefix],
                experiment.rate,
                round(experiment.rate * args.seconds),
                seed=repeat,
                prompt_median=experiment.prompt_median,
                output_median=experiment.output_median,
                shared_prefix=prefix,
            )
            with interleave_server(*experiment.base, *options) as server:
                asyncio.run(replay(server.port, "qwen", poisson_jobs(text, 4, 8, seed=999)))
                before = server.metrics()
                with Monitor([server.pid]) as monitor:
                    results = asyncio.run(replay(server.port, "qwen", jobs))
                after = server.metrics()
            run = {
                "variant": variant,
                "repeat": repeat,
                **summarize(results),
                **{name: after[key] - before[key] for name, key in COUNTERS.items()},
                "machine": monitor.summary(),
                "peak_gpu_mb": after["interleave_gpu_memory_peak_bytes"] / 1e6,
                "raw": raw(results),
            }
            runs.append(run)
            print(
                f"{repeat} {variant:<12} {run['tokens_per_second']:6.1f} tok/s  "
                f"ttft {run['ttft_p50']:.2f} / {run['ttft_p95']:.2f}  "
                f"itl {run['itl_p50']:.3f} / {run['itl_p95']:.3f} / {run['itl_p99']:.3f}  "
                f"cached {run['cached_prompt_fraction']:.0%}  "
                f"preemptions {run['preemptions']:.0f}  failed {run['failed']}",
                flush=True,
            )
            payload = {"environment": environment(), "rate": experiment.rate, "runs": runs}
            save(args.experiment, payload)


if __name__ == "__main__":
    main()
