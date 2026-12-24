"""Latency and throughput against request rate, for three batching policies.

* sequential: one request at a time
* static: up to 16 requests are admitted together, and the next group waits until all are done
* continuous: requests join and leave between iterations

All three run the same engine; only the admission rule differs. Every policy replays the same
arrival trace at a given rate and seed, and the policies take turns so that slow changes in the
machine's state (temperature, other programs) hit all of them.
"""

from __future__ import annotations

import argparse
import asyncio

from common import DATA, MODEL, Monitor, environment, load_runs, save
from interleave.tokenizer import Tokenizer
from loadgen import poisson_jobs, raw, replay, summarize
from server import interleave_server, prioritize

POLICIES = {
    "sequential": ["--max-num-seqs", "1"],
    "static": ["--policy", "static"],
    "continuous": [],
}


def corpus() -> list[int]:
    import pyarrow.parquet as pq

    rows = pq.read_table(DATA / "wikitext2_test.parquet").column("text").to_pylist()
    return Tokenizer(MODEL).encode("".join(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.25, 0.5, 1, 2, 4])
    parser.add_argument("--seconds", type=float, default=45, help="length of the arrival window")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument("--name", default="sweep")
    args = parser.parse_args()

    text = corpus()
    prioritize()
    runs = load_runs(args.name)
    done = {(r["policy"], r["rate"], r["repeat"]) for r in runs}
    for repeat in range(args.repeats):
        for policy in args.policies:
            rates = [rate for rate in args.rates if (policy, rate, repeat) not in done]
            if not rates:
                continue
            with interleave_server(*POLICIES[policy]) as server:
                warmup = poisson_jobs(text, 4, 8, seed=999)
                asyncio.run(replay(server.port, "qwen", warmup))
                for rate in rates:
                    count = max(12, round(rate * args.seconds))
                    jobs = poisson_jobs(text, rate, count, seed=1000 * repeat + round(rate * 100))
                    with Monitor([server.pid]) as monitor:
                        results = asyncio.run(replay(server.port, "qwen", jobs))
                    summary = summarize(results)
                    runs.append(
                        {
                            "policy": policy,
                            "rate": rate,
                            "repeat": repeat,
                            **summary,
                            "machine": monitor.summary(),
                            "peak_gpu_mb": server.metrics()["interleave_gpu_memory_peak_bytes"]
                            / 1e6,
                            "raw": raw(results),
                        }
                    )
                    print(
                        f"{repeat} {policy:<11}{rate:>5} req/s  "
                        f"{summary['tokens_per_second']:6.1f} tok/s  "
                        f"ttft {summary['ttft_p50']:6.2f} / {summary['ttft_p95']:6.2f}  "
                        f"itl {summary['itl_p50']:.3f} / {summary['itl_p95']:.3f}  "
                        f"failed {summary['failed']}",
                        flush=True,
                    )
                    save(args.name, {"environment": environment(), "runs": runs})


if __name__ == "__main__":
    main()
