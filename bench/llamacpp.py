"""The same load against llama.cpp, as an outside point of reference.

Expects the official Windows Vulkan build in bin/llama and GGUF files in models/gguf. Both servers
get the same arrival trace, 16 seats and the same client.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from common import ROOT, Monitor, environment, load_runs, save
from loadgen import poisson_jobs, raw, replay, summarize
from server import Server, interleave_server, prioritize, running
from sweep import corpus

PORT = 8012
SEATS = 16
CONTEXT = 1088
GGUF = ROOT / "models" / "gguf" / "qwen2.5-0.5b-instruct-{}.gguf"


def llama_command(weights: str) -> list[str]:
    return [
        str(ROOT / "bin" / "llama" / "llama-server.exe"),
        *("-m", str(GGUF).format(weights)),
        *("--gpu-layers", "99", "--parallel", str(SEATS), "--ctx-size", str(SEATS * CONTEXT)),
        *("--port", str(PORT)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=float, default=4)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    prioritize()
    text = corpus()
    servers: dict[str, Callable[[], AbstractContextManager[Server]]] = {
        "interleave fp32": lambda: interleave_server("--dtype", "fp32"),
        "interleave int4": lambda: interleave_server("--dtype", "fp32", "--quantization", "int4"),
        "llama.cpp fp16": lambda: running(llama_command("fp16"), PORT, "llama"),
        "llama.cpp q4_0": lambda: running(llama_command("q4_0"), PORT, "llama"),
    }
    runs = load_runs("llamacpp")
    done = {(r["server"], r["repeat"]) for r in runs}
    for repeat in range(args.repeats):
        jobs = poisson_jobs(text, args.rate, round(args.rate * args.seconds), seed=50 + repeat)
        for name, start in servers.items():
            missing = "llama.cpp" in name and not Path(str(GGUF).format(name.split()[1])).exists()
            if missing or (name, repeat) in done:
                continue
            with start() as server:
                # The Vulkan driver compiles a pipeline when it first meets a batch size, which can
                # take tens of seconds. The warm-up is as heavy as the measurement to get past it.
                asyncio.run(replay(server.port, "qwen", poisson_jobs(text, 8, 64, seed=999)))
                with Monitor([server.pid]) as monitor:
                    results = asyncio.run(replay(server.port, "qwen", jobs))
            summary = summarize(results)
            keys = ("tokens_per_second", "ttft_p50", "ttft_p95", "itl_p50", "itl_p95", "failed")
            print(repeat, name, {k: round(summary[k], 3) for k in keys}, flush=True)
            runs.append(
                {
                    "server": name,
                    "repeat": repeat,
                    **summary,
                    "machine": monitor.summary(),
                    "raw": raw(results),
                }
            )
            payload = {"environment": environment(), "llama_cpp": "b13678 (Vulkan)", "runs": runs}
            save("llamacpp", {"rate": args.rate, **payload})


if __name__ == "__main__":
    main()
