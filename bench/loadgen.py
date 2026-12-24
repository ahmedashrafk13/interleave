"""Open-loop load generator for any OpenAI-style /v1/completions endpoint.

Open loop means that arrival times are fixed in advance (a Poisson process) and do not wait for
earlier answers. A closed loop would slow down together with an overloaded server and hide the
queueing that real users would see. Latency is counted from the planned arrival time, so a client
that falls behind cannot hide it either.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

from common import percentile


@dataclass(frozen=True)
class Job:
    at: float
    prompt: list[int]
    max_tokens: int


@dataclass
class Result:
    at: float
    prompt_tokens: int
    max_tokens: int
    # Arrival time of every streamed event, relative to `at`.
    times: list[float]
    output_tokens: int = 0
    cached_tokens: int = 0
    error: str | None = None


def clipped_lognormal(rng: random.Random, median: float, sigma: float, low: int, high: int) -> int:
    return max(low, min(high, round(median * 2.718281828 ** rng.gauss(0, sigma))))


def poisson_jobs(
    corpus: list[int],
    rate: float,
    count: int,
    seed: int,
    prompt_median: float = 128,
    output_median: float = 64,
    shared_prefix: list[int] | None = None,
) -> list[Job]:
    """Prompts are slices of real text; lengths are lognormal, as in published serving traces."""
    rng = random.Random(seed)
    at = 0.0
    jobs = []
    for _ in range(count):
        at += rng.expovariate(rate)
        size = clipped_lognormal(rng, prompt_median, 0.8, 16, 768)
        start = rng.randrange(len(corpus) - size)
        prompt = (shared_prefix or []) + corpus[start : start + size]
        jobs.append(Job(at, prompt, clipped_lognormal(rng, output_median, 0.6, 8, 256)))
    return jobs


async def _send(port: int, model: str, job: Job, zero: float) -> Result:
    await asyncio.sleep(max(0.0, zero + job.at - time.perf_counter()))
    result = Result(job.at, len(job.prompt), job.max_tokens, [])
    body = json.dumps(
        {
            "model": model,
            "prompt": job.prompt,
            "max_tokens": job.max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    head = (
        f"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode()
    # A raw socket instead of an HTTP library keeps the client cheap: it shares four busy cores
    # with the server it measures.
    reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=2**20)
    try:
        writer.write(head + body)
        await writer.drain()
        status = (await reader.readline()).split()[1]
        if status != b"200":
            result.error = f"HTTP {status.decode()}: {(await reader.read())[-200:]!r}"
            return result
        async for line in reader:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            now = time.perf_counter() - zero - job.at
            event: dict[str, Any] = json.loads(line[6:])
            if "error" in event:
                result.error = str(event["error"])
            if usage := event.get("usage"):
                result.output_tokens = usage["completion_tokens"]
                details = usage.get("prompt_tokens_details") or {}
                result.cached_tokens = details.get("cached_tokens", 0)
            if event.get("choices"):
                result.times.append(now)
    finally:
        writer.close()
    return result


async def replay(port: int, model: str, jobs: list[Job]) -> list[Result]:
    zero = time.perf_counter() + 0.2
    return list(await asyncio.gather(*(_send(port, model, job, zero) for job in jobs)))


def summarize(results: list[Result]) -> dict[str, Any]:
    failed = [r for r in results if r.error or not r.times]
    good = [r for r in results if not r.error and r.times]
    ttft = [r.times[0] for r in good]
    gaps = [b - a for r in good for a, b in zip(r.times, r.times[1:], strict=False)]
    end = max(r.at + r.times[-1] for r in good)
    span = end - min(r.at for r in good)
    return {
        "requests": len(results),
        "failed": len(failed),
        "first_error": failed[0].error if failed else None,
        "seconds": span,
        "output_tokens": sum(r.output_tokens for r in good),
        "tokens_per_second": sum(r.output_tokens for r in good) / span,
        "requests_per_second": len(good) / span,
        "cached_prompt_fraction": sum(r.cached_tokens for r in good)
        / sum(r.prompt_tokens for r in good),
        "ttft_p50": percentile(ttft, 50),
        "ttft_p95": percentile(ttft, 95),
        "itl_p50": percentile(gaps, 50),
        "itl_p95": percentile(gaps, 95),
        "itl_p99": percentile(gaps, 99),
        "e2e_p50": percentile([r.times[-1] for r in good], 50),
        "e2e_p95": percentile([r.times[-1] for r in good], 95),
    }


def raw(results: list[Result]) -> list[dict[str, Any]]:
    """Per-request records, compact enough to commit."""
    out = []
    for r in results:
        record = asdict(r)
        times = record.pop("times")
        record["at"] = round(r.at, 3)
        record["ttft"] = round(times[0], 4) if times else None
        record["end"] = round(times[-1], 4) if times else None
        out.append(record)
    return out
